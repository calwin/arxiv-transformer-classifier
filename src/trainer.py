"""
Training loop with learning rate warmup, gradient clipping,
mixed precision, and MLflow experiment tracking.
"""

import time
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


class WarmupCosineScheduler:
    """
    Learning rate scheduler with linear warmup + cosine decay.

    Why this schedule:
    - Warmup prevents early training instability (random weights → wild gradients)
    - Cosine decay smoothly reduces LR without sharp drops
    - Standard for transformer training since BERT/GPT
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.current_step = 0

    def step(self):
        self.current_step += 1

        if self.current_step <= self.warmup_steps:
            # Linear warmup
            scale = self.current_step / max(1, self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            scale = max(self.min_lr / self.base_lrs[0], 0.5 * (1 + math.cos(math.pi * progress)))

        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group["lr"] = base_lr * scale

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]


class Trainer:
    """
    Training engine for the custom transformer classifier.

    Features:
    - Mixed precision training (MPS/CUDA/CPU auto-detect)
    - Gradient clipping (prevents exploding gradients in transformers)
    - Learning rate warmup + cosine decay
    - Early stopping on validation loss
    - MLflow experiment tracking
    - Best model checkpointing
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        save_dir: str = "models",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Device selection: MPS (M1 Mac) > CUDA > CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("Using Apple M1 MPS acceleration")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"Using CUDA: {torch.cuda.get_device_name()}")
        else:
            self.device = torch.device("cpu")
            print("Using CPU")

        self.model.to(self.device)

        # Loss function
        self.multi_label = config.get("multi_label", False)
        if self.multi_label:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            # Class weighting: give higher weight to rare classes
            weight = None
            if config.get("class_weights", False):
                from collections import Counter
                label_counts = Counter()
                for _, labels in train_loader.dataset:
                    label_counts[labels.item() if isinstance(labels, torch.Tensor) else labels] += 1
                num_classes = config.get("num_classes", len(label_counts))
                total = sum(label_counts.values())
                weight = torch.tensor(
                    [total / (num_classes * label_counts.get(i, 1)) for i in range(num_classes)],
                    dtype=torch.float,
                ).to(self.device)
                print(f"Class weights: {[f'{w:.2f}' for w in weight.tolist()]}")

            self.criterion = nn.CrossEntropyLoss(
                weight=weight,
                label_smoothing=config.get("label_smoothing", 0.1)
            )

        # Optimizer: AdamW (weight decay decoupled from gradient)
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("lr", 3e-4),
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=config.get("weight_decay", 0.01),
        )

        # LR scheduler
        total_steps = len(train_loader) * config.get("epochs", 20)
        warmup_steps = int(total_steps * config.get("warmup_ratio", 0.1))
        self.scheduler = WarmupCosineScheduler(
            self.optimizer, warmup_steps, total_steps
        )

        # Gradient clipping
        self.max_grad_norm = config.get("max_grad_norm", 1.0)

        # Early stopping
        self.patience = config.get("patience", 5)
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        # Mixed precision (CUDA only — MPS has limited support)
        self.use_amp = config.get("use_amp", False) and self.device.type == "cuda"
        self.scaler = GradScaler() if self.use_amp else None

    def train_epoch(self) -> dict:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        start = time.time()

        for batch_idx, (input_ids, labels) in enumerate(self.train_loader):
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(input_ids)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(input_ids)
                loss = self.criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

            self.scheduler.step()

            total_loss += loss.item()

            if not self.multi_label:
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        elapsed = time.time() - start
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total if total > 0 else 0

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "lr": self.scheduler.get_lr(),
            "time": elapsed,
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for input_ids, labels in self.val_loader:
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(input_ids)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()

            if not self.multi_label:
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total if total > 0 else 0

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "predictions": all_preds,
            "labels": all_labels,
        }

    def train(self) -> dict:
        """Full training loop with early stopping and logging."""
        epochs = self.config.get("epochs", 20)
        experiment_name = self.config.get("experiment_name", "arxiv-transformer")

        # MLflow tracking
        if HAS_MLFLOW:
            mlflow.set_experiment(experiment_name)
            run = mlflow.start_run(run_name=self.config.get("run_name", "custom-transformer"))
            mlflow.log_params({
                "d_model": self.config.get("d_model", 256),
                "num_heads": self.config.get("num_heads", 4),
                "num_layers": self.config.get("num_layers", 4),
                "d_ff": self.config.get("d_ff", 512),
                "lr": self.config.get("lr", 3e-4),
                "batch_size": self.config.get("batch_size", 32),
                "max_len": self.config.get("max_len", 256),
                "vocab_size": self.config.get("vocab_size", 15000),
                "dropout": self.config.get("dropout", 0.1),
                "weight_decay": self.config.get("weight_decay", 0.01),
                "total_params": self.model.count_parameters(),
                "device": str(self.device),
            })

        print(f"\n{'='*60}")
        print(f"Training: {self.model.count_parameters():,} parameters")
        print(f"Device: {self.device}")
        print(f"Epochs: {epochs}, Patience: {self.patience}")
        print(f"{'='*60}\n")

        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

        for epoch in range(1, epochs + 1):
            # Train
            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            # Log
            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"].append(val_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_acc"].append(val_metrics["accuracy"])
            history["lr"].append(train_metrics["lr"])

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f} | "
                f"LR: {train_metrics['lr']:.2e} | "
                f"Time: {train_metrics['time']:.1f}s"
            )

            if HAS_MLFLOW:
                mlflow.log_metrics({
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "val_accuracy": val_metrics["accuracy"],
                    "learning_rate": train_metrics["lr"],
                }, step=epoch)

            # Early stopping + checkpointing
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.patience_counter = 0
                # Save best model
                save_path = self.save_dir / "best_model.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "config": self.config,
                }, save_path)
                print(f"  ✓ Best model saved (val_loss: {val_metrics['loss']:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch} (patience={self.patience})")
                    break

        if HAS_MLFLOW:
            mlflow.log_metric("best_val_loss", self.best_val_loss)
            mlflow.end_run()

        return history

    def load_best_model(self):
        """Load the best checkpoint."""
        save_path = self.save_dir / "best_model.pt"
        checkpoint = torch.load(save_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best model from epoch {checkpoint['epoch']}")
        return checkpoint
