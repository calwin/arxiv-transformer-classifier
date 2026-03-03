#!/usr/bin/env python3
"""
Main training script — runs custom transformer + baselines.

Usage:
    python train.py                    # Full run (transformer + baselines)
    python train.py --skip-baselines   # Custom transformer only
    python train.py --baselines-only   # Baselines only (no custom model)
"""

import argparse
import json
import sys
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from configs.default import CONFIG
from src.dataset import (
    load_arxiv_data, create_dataloaders, ArxivTokenizer,
    ARXIV_LABELS, NUM_CLASSES, IDX2LABEL,
)
from src.model import build_model
from src.trainer import Trainer
from src.evaluate import evaluate_model, compare_models
from src.baselines import TFIDFBaseline, DistilBERTBaseline


def main():
    parser = argparse.ArgumentParser(description="arXiv Transformer Classifier")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip baseline models")
    parser.add_argument("--baselines-only", action="store_true", help="Run baselines only")
    parser.add_argument("--data-dir", type=str, default=CONFIG["data_dir"], help="Data directory")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=CONFIG["lr"])
    args = parser.parse_args()

    # Update config from args
    CONFIG["data_dir"] = args.data_dir
    CONFIG["epochs"] = args.epochs
    CONFIG["batch_size"] = args.batch_size
    CONFIG["lr"] = args.lr
    CONFIG["num_classes"] = NUM_CLASSES

    save_dir = Path(CONFIG["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    # ─── Load data ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_data, val_data, test_data = load_arxiv_data(CONFIG["data_dir"], max_samples=CONFIG["max_samples"])

    # Extract texts and labels for baselines
    train_texts = [s["text"] for s in train_data]
    val_texts = [s["text"] for s in val_data]
    test_texts = [s["text"] for s in test_data]
    train_labels = [s["primary_label"] for s in train_data]
    val_labels = [s["primary_label"] for s in val_data]
    test_labels = [s["primary_label"] for s in test_data]

    all_results = {}

    # ─── Baseline 1: TF-IDF ──────────────────────────────────
    if not args.baselines_only or CONFIG["run_tfidf"]:
        if not args.skip_baselines and CONFIG["run_tfidf"]:
            tfidf = TFIDFBaseline()
            tfidf_results = tfidf.train_and_evaluate(
                train_texts, train_labels,
                test_texts, test_labels,
                label_names=ARXIV_LABELS,
                experiment_name=CONFIG["experiment_name"],
            )
            all_results["TF-IDF + LogReg"] = tfidf_results

    # ─── Custom Transformer ──────────────────────────────────
    if not args.baselines_only:
        print("\n" + "=" * 60)
        print("TRAINING TOKENIZER")
        print("=" * 60)

        tokenizer = ArxivTokenizer(
            vocab_size=CONFIG["vocab_size"],
            max_length=CONFIG["max_len"],
        )
        tokenizer.train(train_texts, save_path=CONFIG["tokenizer_path"])
        CONFIG["vocab_size"] = tokenizer.actual_vocab_size
        print(f"Actual vocab size: {CONFIG['vocab_size']}")

        print("\n" + "=" * 60)
        print("CREATING DATALOADERS")
        print("=" * 60)

        train_loader, val_loader, test_loader = create_dataloaders(
            train_data, val_data, test_data,
            tokenizer, batch_size=CONFIG["batch_size"],
            multi_label=CONFIG["multi_label"],
        )

        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches:   {len(val_loader)}")
        print(f"Test batches:  {len(test_loader)}")

        print("\n" + "=" * 60)
        print("BUILDING MODEL")
        print("=" * 60)

        model = build_model(CONFIG)
        print(f"Architecture: {CONFIG['num_layers']}L-{CONFIG['d_model']}d-{CONFIG['num_heads']}H")
        print(f"Parameters:   {model.count_parameters():,}")
        print(f"Classes:      {NUM_CLASSES} ({', '.join(ARXIV_LABELS)})")

        # Train
        trainer = Trainer(model, train_loader, val_loader, CONFIG, save_dir=str(save_dir))
        history = trainer.train()

        # Load best model and evaluate
        trainer.load_best_model()

        # Device
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        custom_results = evaluate_model(
            model, test_loader, device,
            label_names=ARXIV_LABELS,
            save_dir=str(save_dir),
            model_name="Custom-Transformer-4L-256d",
        )
        custom_results["parameters"] = model.count_parameters()
        all_results["Custom Transformer (4L-256d)"] = custom_results

        # Save training history
        with open(save_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)

    # ─── Baseline 2: DistilBERT ──────────────────────────────
    if not args.skip_baselines and CONFIG["run_distilbert"]:
        distilbert = DistilBERTBaseline(
            num_classes=NUM_CLASSES,
            max_length=CONFIG["max_len"],
            lr=CONFIG["distilbert_lr"],
        )
        distilbert_results = distilbert.train_and_evaluate(
            train_texts, train_labels,
            val_texts, val_labels,
            test_texts, test_labels,
            label_names=ARXIV_LABELS,
            epochs=CONFIG["distilbert_epochs"],
            batch_size=CONFIG["distilbert_batch_size"],
            experiment_name=CONFIG["experiment_name"],
        )
        all_results["DistilBERT (fine-tuned)"] = distilbert_results

    # ─── Compare all models ──────────────────────────────────
    if len(all_results) > 1:
        compare_models(all_results, save_dir=str(save_dir))

    # Save results
    serializable = {}
    for name, metrics in all_results.items():
        serializable[name] = {
            k: v for k, v in metrics.items()
            if k not in ("confusion_matrix", "report", "report_str")
        }
    with open(save_dir / "results.json", "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"\nAll results saved to {save_dir}/results.json")
    print("Done!")


if __name__ == "__main__":
    main()
