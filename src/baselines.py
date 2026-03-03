"""
Baseline models for comparison:
1. TF-IDF + Logistic Regression (classical ML)
2. DistilBERT fine-tuned (pretrained transformer)

Your custom transformer sits between these two — if it beats TF-IDF
and approaches DistilBERT, that proves the architecture works.
"""

import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


# ─── Baseline 1: TF-IDF + Logistic Regression ────────────────────

class TFIDFBaseline:
    """
    Classical ML baseline.

    TF-IDF vectorization + Logistic Regression.
    This is the floor — your transformer should beat this.

    Why this baseline matters:
    - Shows you understand classical approaches
    - If your custom transformer can't beat TF-IDF, something's wrong
    - Interviewers expect you to know when deep learning is overkill
    """

    def __init__(self, max_features: int = 20000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,     # Apply log normalization to TF
            strip_accents="unicode",
            min_df=2,
        )
        self.classifier = LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=-1,
        )

    def train_and_evaluate(
        self,
        train_texts: list[str],
        train_labels: list[int],
        test_texts: list[str],
        test_labels: list[int],
        label_names: list[str],
        experiment_name: str = "arxiv-transformer",
    ) -> dict:
        """Train TF-IDF + LR and evaluate."""

        print("\n" + "=" * 60)
        print("BASELINE: TF-IDF + Logistic Regression")
        print("=" * 60)

        # Fit TF-IDF
        start = time.time()
        X_train = self.vectorizer.fit_transform(train_texts)
        X_test = self.vectorizer.transform(test_texts)

        print(f"TF-IDF vocabulary size: {len(self.vectorizer.vocabulary_):,}")
        print(f"Feature matrix: {X_train.shape}")

        # Train classifier
        self.classifier.fit(X_train, train_labels)
        train_time = time.time() - start

        # Predict
        start = time.time()
        predictions = self.classifier.predict(X_test)
        inference_time = time.time() - start

        # Metrics
        accuracy = accuracy_score(test_labels, predictions)
        f1_macro = f1_score(test_labels, predictions, average="macro")
        f1_weighted = f1_score(test_labels, predictions, average="weighted")

        report = classification_report(
            test_labels, predictions,
            target_names=label_names,
            digits=4,
        )

        print(f"\nAccuracy:    {accuracy:.4f}")
        print(f"F1 (macro):  {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Train time:  {train_time:.1f}s")
        print(f"Inference:   {inference_time:.3f}s ({len(test_texts)} samples)")
        print(f"\n{report}")

        # MLflow logging
        if HAS_MLFLOW:
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_name="tfidf-logreg"):
                mlflow.log_params({
                    "model": "TF-IDF + LogisticRegression",
                    "max_features": self.vectorizer.max_features,
                    "ngram_range": str(self.vectorizer.ngram_range),
                    "vocab_size": len(self.vectorizer.vocabulary_),
                })
                mlflow.log_metrics({
                    "test_accuracy": accuracy,
                    "test_f1_macro": f1_macro,
                    "test_f1_weighted": f1_weighted,
                    "train_time_seconds": train_time,
                    "inference_time_seconds": inference_time,
                })

        return {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "train_time": train_time,
            "inference_time": inference_time,
            "report": report,
        }


# ─── Baseline 2: DistilBERT Fine-tuned ───────────────────────────

class DistilBERTBaseline:
    """
    Pretrained transformer baseline.

    Fine-tunes DistilBERT (66M params) on arXiv classification.
    This is the ceiling — your 4-layer custom model won't match it,
    but getting within 5-10% proves your architecture is sound.

    Why DistilBERT over full BERT:
    - 40% smaller, 60% faster, retains 97% of BERT's performance
    - Fits comfortably on M1 Mac (8GB unified memory)
    - Fair comparison point for a small custom model
    """

    def __init__(self, num_classes: int, max_length: int = 256, lr: float = 2e-5):
        self.num_classes = num_classes
        self.max_length = max_length
        self.lr = lr
        self.model = None
        self.tokenizer = None

    def train_and_evaluate(
        self,
        train_texts: list[str],
        train_labels: list[int],
        val_texts: list[str],
        val_labels: list[int],
        test_texts: list[str],
        test_labels: list[int],
        label_names: list[str],
        epochs: int = 3,
        batch_size: int = 16,
        experiment_name: str = "arxiv-transformer",
    ) -> dict:
        """Fine-tune DistilBERT and evaluate."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

        print("\n" + "=" * 60)
        print("BASELINE: DistilBERT Fine-tuned")
        print("=" * 60)

        # Device
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        print(f"Device: {device}")

        # Tokenizer + model
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        self.model = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased",
            num_labels=self.num_classes,
        ).to(device)

        param_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Parameters: {param_count:,}")

        # Tokenize
        def tokenize(texts):
            enc = self.tokenizer(
                texts, padding="max_length", truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            return enc["input_ids"], enc["attention_mask"]

        train_ids, train_mask = tokenize(train_texts)
        val_ids, val_mask = tokenize(val_texts)
        test_ids, test_mask = tokenize(test_texts)

        train_labels_t = torch.tensor(train_labels, dtype=torch.long)
        val_labels_t = torch.tensor(val_labels, dtype=torch.long)
        test_labels_t = torch.tensor(test_labels, dtype=torch.long)

        train_ds = TensorDataset(train_ids, train_mask, train_labels_t)
        val_ds = TensorDataset(val_ids, val_mask, val_labels_t)
        test_ds = TensorDataset(test_ids, test_mask, test_labels_t)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        test_loader = DataLoader(test_ds, batch_size=batch_size)

        # Optimizer
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)

        # Train
        start = time.time()
        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0
            for batch in train_loader:
                ids, mask, labels = [x.to(device) for x in batch]
                optimizer.zero_grad()
                outputs = self.model(input_ids=ids, attention_mask=mask, labels=labels)
                outputs.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += outputs.loss.item()

            # Validation
            self.model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for batch in val_loader:
                    ids, mask, labels = [x.to(device) for x in batch]
                    outputs = self.model(input_ids=ids, attention_mask=mask)
                    preds = outputs.logits.argmax(dim=-1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            avg_loss = total_loss / len(train_loader)
            val_acc = val_correct / val_total
            print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

        train_time = time.time() - start

        # Test evaluation
        self.model.eval()
        all_preds = []
        start = time.time()
        with torch.no_grad():
            for batch in test_loader:
                ids, mask, labels = [x.to(device) for x in batch]
                outputs = self.model(input_ids=ids, attention_mask=mask)
                all_preds.extend(outputs.logits.argmax(dim=-1).cpu().tolist())
        inference_time = time.time() - start

        accuracy = accuracy_score(test_labels, all_preds)
        f1_macro = f1_score(test_labels, all_preds, average="macro")
        f1_weighted = f1_score(test_labels, all_preds, average="weighted")

        report = classification_report(
            test_labels, all_preds,
            target_names=label_names,
            digits=4,
        )

        print(f"\nAccuracy:    {accuracy:.4f}")
        print(f"F1 (macro):  {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Train time:  {train_time:.1f}s")
        print(f"Inference:   {inference_time:.3f}s ({len(test_texts)} samples)")
        print(f"\n{report}")

        # MLflow
        if HAS_MLFLOW:
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_name="distilbert-finetuned"):
                mlflow.log_params({
                    "model": "DistilBERT (fine-tuned)",
                    "parameters": param_count,
                    "epochs": epochs,
                    "lr": self.lr,
                    "batch_size": batch_size,
                })
                mlflow.log_metrics({
                    "test_accuracy": accuracy,
                    "test_f1_macro": f1_macro,
                    "test_f1_weighted": f1_weighted,
                    "train_time_seconds": train_time,
                    "inference_time_seconds": inference_time,
                })

        return {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "train_time": train_time,
            "inference_time": inference_time,
            "parameters": param_count,
            "report": report,
        }
