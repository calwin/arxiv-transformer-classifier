# arXiv Paper Classifier — Custom Transformer from Scratch

A multi-class text classifier for arXiv CS papers, built with a **hand-written transformer encoder** in PyTorch. No `nn.TransformerEncoder`, no pre-built architectures — every layer (multi-head attention, positional encoding, feed-forward networks) implemented from scratch.

The project compares three approaches to demonstrate when transformers shine and when simpler methods win:

| Model | Parameters | Accuracy | F1 Macro |
|---|---|---|---|
| TF-IDF + Logistic Regression | ~200K | 76.5% | 70.5% |
| **Custom Transformer (4L-256d)** | **2.7M** | **70.6%** | **67.0%** |
| DistilBERT (fine-tuned) | 66M | 77.3% | 72.7% |

**Key finding:** TF-IDF beats the from-scratch transformer with limited data (100K samples). Pretraining is what makes transformers dominant — DistilBERT's billions of words of prior knowledge give it the edge.

## Architecture

The custom transformer classifier:

```
Input Text
    |
BPE Tokenizer (15K vocab)
    |
Token Embedding (15K x 256) + Sinusoidal Positional Encoding
    |
4x Transformer Encoder Blocks:
    |-- Pre-LayerNorm
    |-- Multi-Head Self-Attention (4 heads, d_k=64)
    |-- Residual Connection + Dropout
    |-- Pre-LayerNorm
    |-- Position-wise Feed-Forward (256 -> 512 -> 256, GELU)
    |-- Residual Connection + Dropout
    |
Final LayerNorm
    |
Mean Pooling (ignore padding)
    |
Classification Head (256 -> 256 -> 11 classes)
```

## Categories

Classifies papers into 11 arXiv CS/Stats categories:

`cs.AI` `cs.CL` `cs.CV` `cs.LG` `cs.CR` `cs.DS` `cs.SE` `cs.RO` `cs.NE` `cs.IR` `stat.ML`

## Project Structure

```
arxiv-transformer-classifier/
├── src/
│   ├── model.py          # Transformer encoder built from scratch
│   ├── dataset.py         # BPE tokenizer, data loading, PyTorch datasets
│   ├── trainer.py         # Training loop, LR warmup, early stopping
│   ├── evaluate.py        # Metrics, confusion matrix, model comparison
│   └── baselines.py       # TF-IDF + LogReg, DistilBERT fine-tuning
├── configs/
│   └── default.py         # All hyperparameters in one place
├── notebooks/
│   └── arxiv_transformer_colab.ipynb  # Self-contained Colab notebook
├── train.py               # Main entry point
└── requirements.txt
```

## Quick Start

### Local (M1 Mac / CPU)

```bash
# Install dependencies
pip install -r requirements.txt

# Download the arXiv dataset from Kaggle
# https://www.kaggle.com/datasets/Cornell-University/arxiv
# Place arxiv-metadata-oai-snapshot.json in data/

# Train
python train.py
```

### Google Colab (GPU)

Open `notebooks/arxiv_transformer_colab.ipynb` in Colab with a T4 GPU runtime. The notebook is self-contained — all code in one file, with Kaggle API download built in.

## Training Details

- **Optimizer:** AdamW (lr=3e-4, weight_decay=0.01)
- **LR Schedule:** Linear warmup (10% steps) + cosine decay
- **Regularization:** Dropout (0.3), label smoothing (0.1), weight decay, class weighting
- **Early stopping:** Patience of 5 epochs on validation loss
- **Mixed precision:** Enabled on CUDA (AMP)
- **Experiment tracking:** MLflow

## What I Learned

- **Baselines matter.** TF-IDF + Logistic Regression is a strong baseline that trained in 30 seconds and outperformed a from-scratch transformer. Always establish a floor before building complex models.
- **Pretraining is the difference.** DistilBERT beat everything with just 3 epochs of fine-tuning because it already understands language from pretraining on billions of words.
- **Overfitting is the main challenge** when training transformers from scratch on limited data. Addressed with dropout, weight decay, label smoothing, more data, and class weighting.
- **Class imbalance hurts.** Without inverse frequency weighting, the model ignored rare categories (stat.ML F1: 0.32). With weighting, rare class performance improved significantly (F1: 0.45).
- **The same building blocks power LLMs.** The multi-head attention, feed-forward layers, and residual connections in this project are the same components inside GPT-4 and Claude — just scaled up thousands of times.

## Dataset

[arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) from Kaggle (Cornell University). ~2.3M papers, filtered to 100K CS/Stats papers with abstracts.

## Requirements

- Python 3.9+
- PyTorch 2.0+
- See `requirements.txt` for full list
