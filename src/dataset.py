"""
arXiv dataset loading, tokenization, and preprocessing.

Downloads the dataset from Kaggle/HuggingFace, tokenizes abstracts
using a BPE tokenizer, and creates PyTorch DataLoaders.
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors


# ─── Label definitions ────────────────────────────────────────────

# Top arXiv CS categories for multi-class classification
ARXIV_LABELS = [
    "cs.AI",   # Artificial Intelligence
    "cs.CL",   # Computation and Language (NLP)
    "cs.CV",   # Computer Vision
    "cs.LG",   # Machine Learning
    "cs.CR",   # Cryptography and Security
    "cs.DS",   # Data Structures and Algorithms
    "cs.SE",   # Software Engineering
    "cs.RO",   # Robotics
    "cs.NE",   # Neural and Evolutionary Computing
    "cs.IR",   # Information Retrieval
    "stat.ML", # Statistics - Machine Learning
]

LABEL2IDX = {label: idx for idx, label in enumerate(ARXIV_LABELS)}
IDX2LABEL = {idx: label for label, idx in LABEL2IDX.items()}
NUM_CLASSES = len(ARXIV_LABELS)


# ─── BPE Tokenizer ───────────────────────────────────────────────

class ArxivTokenizer:
    """
    BPE tokenizer trained on arXiv abstracts.

    Why BPE over word-level:
    - Handles scientific terminology (subwords like 'transform' + 'er')
    - Fixed vocab size regardless of corpus
    - Handles unknown words gracefully via subword decomposition
    """

    SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]

    def __init__(self, vocab_size: int = 15000, max_length: int = 256):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.tokenizer = None
        self.pad_token_id = 0
        self.unk_token_id = 1

    def train(self, texts: list[str], save_path: Optional[str] = None):
        """Train BPE tokenizer on a list of texts."""
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.SPECIAL_TOKENS,
            min_frequency=2,
            show_progress=True,
        )

        tokenizer.train_from_iterator(texts, trainer=trainer)

        # Add post-processing to add [CLS] at start
        cls_id = tokenizer.token_to_id("[CLS]")
        sep_id = tokenizer.token_to_id("[SEP]")
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"[CLS]:0 $A:0 [SEP]:0",
            pair=f"[CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1",
            special_tokens=[
                ("[CLS]", cls_id),
                ("[SEP]", sep_id),
            ],
        )

        # Enable padding and truncation
        tokenizer.enable_padding(
            pad_id=self.pad_token_id,
            pad_token="[PAD]",
            length=self.max_length,
        )
        tokenizer.enable_truncation(max_length=self.max_length)

        self.tokenizer = tokenizer

        if save_path:
            tokenizer.save(save_path)
            print(f"Tokenizer saved to {save_path}")

        return self

    def load(self, path: str):
        """Load a pre-trained tokenizer."""
        self.tokenizer = Tokenizer.from_file(path)
        self.tokenizer.enable_padding(
            pad_id=self.pad_token_id,
            pad_token="[PAD]",
            length=self.max_length,
        )
        self.tokenizer.enable_truncation(max_length=self.max_length)
        return self

    def encode(self, text: str) -> list[int]:
        """Encode a single text to token IDs."""
        return self.tokenizer.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode a batch of texts."""
        return [enc.ids for enc in self.tokenizer.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back to text."""
        return self.tokenizer.decode(ids)

    @property
    def actual_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()


# ─── Dataset ──────────────────────────────────────────────────────

class ArxivDataset(Dataset):
    """
    PyTorch Dataset for arXiv paper classification.

    Each sample: (token_ids, label_index)

    For multi-label: each sample would be (token_ids, multi_hot_vector)
    but we start with multi-class (single primary category).
    """

    def __init__(self, texts: list[str], labels: list[int], tokenizer: ArxivTokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        token_ids = self.tokenizer.encode(self.texts[idx])
        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class ArxivMultiLabelDataset(Dataset):
    """
    Multi-label version — a paper can belong to multiple categories.
    Labels are multi-hot encoded vectors.
    """

    def __init__(self, texts: list[str], label_sets: list[list[int]], tokenizer: ArxivTokenizer, num_classes: int):
        self.texts = texts
        self.label_sets = label_sets
        self.tokenizer = tokenizer
        self.num_classes = num_classes

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        token_ids = self.tokenizer.encode(self.texts[idx])

        # Multi-hot encoding
        label_vec = torch.zeros(self.num_classes, dtype=torch.float)
        for label_idx in self.label_sets[idx]:
            label_vec[label_idx] = 1.0

        return (
            torch.tensor(token_ids, dtype=torch.long),
            label_vec,
        )


# ─── Data loading & preprocessing ────────────────────────────────

def load_arxiv_data(data_dir: str, max_samples: int = 50000) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Load arXiv dataset from JSON lines file.

    Expected format (arxiv-metadata-oai-snapshot.json from Kaggle):
    Each line is a JSON object with keys: id, title, abstract, categories, ...

    Returns:
        train, val, test splits as lists of dicts
    """
    data_path = Path(data_dir)

    # Try different possible file names
    possible_files = [
        data_path / "arxiv-metadata-oai-snapshot.json",
        data_path / "arxiv_data.json",
        data_path / "data.json",
    ]

    json_file = None
    for f in possible_files:
        if f.exists():
            json_file = f
            break

    if json_file is None:
        raise FileNotFoundError(
            f"No arxiv data file found in {data_dir}. "
            f"Download from: https://www.kaggle.com/datasets/Cornell-University/arxiv"
        )

    print(f"Loading data from {json_file}...")

    samples = []
    skipped = 0

    with open(json_file, "r") as f:
        for line in f:
            try:
                paper = json.loads(line.strip())
            except json.JSONDecodeError:
                skipped += 1
                continue

            abstract = paper.get("abstract", "").strip()
            categories = paper.get("categories", "").split()

            if not abstract or len(abstract) < 50:
                skipped += 1
                continue

            # Filter to our target categories
            matched_labels = [
                LABEL2IDX[cat] for cat in categories if cat in LABEL2IDX
            ]

            if not matched_labels:
                skipped += 1
                continue

            samples.append({
                "text": abstract,
                "labels": matched_labels,
                "primary_label": matched_labels[0],
                "categories": [cat for cat in categories if cat in LABEL2IDX],
            })

    print(f"Loaded {len(samples)} papers, skipped {skipped}")

    # Shuffle deterministically
    import random
    rng = random.Random(42)
    rng.shuffle(samples)

    # Limit samples for M1 Mac feasibility
    samples = samples[:max_samples]

    # Split: 80% train, 10% val, 10% test
    n = len(samples)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train = samples[:train_end]
    val = samples[train_end:val_end]
    test = samples[val_end:]

    print(f"Split: {len(train)} train, {len(val)} val, {len(test)} test")

    # Print class distribution
    train_labels = Counter(s["primary_label"] for s in train)
    print("\nClass distribution (train):")
    for idx in sorted(train_labels.keys()):
        print(f"  {IDX2LABEL[idx]}: {train_labels[idx]}")

    return train, val, test


def create_dataloaders(
    train_data: list[dict],
    val_data: list[dict],
    test_data: list[dict],
    tokenizer: ArxivTokenizer,
    batch_size: int = 32,
    multi_label: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders from preprocessed data."""

    if multi_label:
        train_ds = ArxivMultiLabelDataset(
            [s["text"] for s in train_data],
            [s["labels"] for s in train_data],
            tokenizer, NUM_CLASSES,
        )
        val_ds = ArxivMultiLabelDataset(
            [s["text"] for s in val_data],
            [s["labels"] for s in val_data],
            tokenizer, NUM_CLASSES,
        )
        test_ds = ArxivMultiLabelDataset(
            [s["text"] for s in test_data],
            [s["labels"] for s in test_data],
            tokenizer, NUM_CLASSES,
        )
    else:
        train_ds = ArxivDataset(
            [s["text"] for s in train_data],
            [s["primary_label"] for s in train_data],
            tokenizer,
        )
        val_ds = ArxivDataset(
            [s["text"] for s in val_data],
            [s["primary_label"] for s in val_data],
            tokenizer,
        )
        test_ds = ArxivDataset(
            [s["text"] for s in test_data],
            [s["primary_label"] for s in test_data],
            tokenizer,
        )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader
