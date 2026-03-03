"""
Default configuration for arXiv transformer classifier.
Tuned for M1 Mac (8-16GB unified memory).
"""

CONFIG = {
    # ─── Data ─────────────────────────────────────
    "data_dir": "data",
    "max_samples": 100000,      # Limit for M1 feasibility
    "max_len": 256,             # Token sequence length
    "vocab_size": 15000,        # BPE vocabulary size
    "batch_size": 32,

    # ─── Model Architecture ───────────────────────
    "d_model": 256,             # Embedding dimension
    "num_heads": 4,             # Attention heads (256/4 = 64 per head)
    "num_layers": 4,            # Encoder blocks
    "d_ff": 512,                # Feed-forward inner dim (2x d_model)
    "dropout": 0.3,
    "pooling": "mean",          # 'mean' or 'cls'
    "pad_idx": 0,

    # ─── Training ─────────────────────────────────
    "epochs": 20,
    "lr": 3e-4,                 # Peak learning rate
    "weight_decay": 0.01,       # AdamW weight decay
    "warmup_ratio": 0.1,        # 10% warmup steps
    "max_grad_norm": 1.0,       # Gradient clipping
    "label_smoothing": 0.1,     # Prevents overconfident predictions
    "patience": 5,              # Early stopping patience
    "use_amp": False,           # Mixed precision (CUDA only)

    # ─── Multi-label ──────────────────────────────
    "multi_label": False,       # Set True for BCEWithLogitsLoss

    # ─── Baselines ────────────────────────────────
    "run_tfidf": True,
    "run_distilbert": True,
    "distilbert_epochs": 3,
    "distilbert_lr": 2e-5,
    "distilbert_batch_size": 16,

    # ─── MLflow ───────────────────────────────────
    "experiment_name": "arxiv-transformer",
    "run_name": "custom-transformer-4L-256d-v2",
    "class_weights": True,          # Weight loss by inverse class frequency

    # ─── Paths ────────────────────────────────────
    "save_dir": "models",
    "tokenizer_path": "models/tokenizer.json",
}
