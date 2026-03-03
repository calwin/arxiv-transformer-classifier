"""
Custom Transformer Classifier — built from scratch in PyTorch.
No nn.TransformerEncoder, no Hugging Face. Every layer hand-written.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Scaled Dot-Product Multi-Head Attention.

    Q, K, V projections → split into heads → scaled dot product →
    concatenate → output projection.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q, K, V projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # Project and reshape: (batch, seq, d_model) → (batch, heads, seq, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        # scores: (batch, heads, seq_q, seq_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            # mask: (batch, 1, 1, seq_k) for padding
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        context = torch.matmul(attn_weights, V)

        # Reshape back: (batch, heads, seq, d_k) → (batch, seq, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        return self.W_o(context), attn_weights


class PositionwiseFeedForward(nn.Module):
    """
    Two-layer feed-forward network with GELU activation.
    FFN(x) = GELU(xW1 + b1)W2 + b2
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from 'Attention Is All You Need'.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerEncoderBlock(nn.Module):
    """
    Single transformer encoder block.
    Pre-norm architecture (LayerNorm before attention/FFN, not after).
    Modern LLMs use pre-norm — it's more stable for training.

    x → LayerNorm → MultiHeadAttention → Residual →
      → LayerNorm → FeedForward → Residual
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-norm self-attention with residual
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed, mask)
        x = x + self.dropout(attn_out)

        # Pre-norm feed-forward with residual
        normed = self.norm2(x)
        ff_out = self.ffn(normed)
        x = x + self.dropout(ff_out)

        return x, attn_weights


class TransformerClassifier(nn.Module):
    """
    Custom Transformer for text classification.

    Architecture:
        Token Embedding → Positional Encoding →
        N × TransformerEncoderBlock →
        [CLS] token pooling (or mean pooling) →
        Classification Head

    Args:
        vocab_size: Size of vocabulary
        d_model: Embedding/hidden dimension (256)
        num_heads: Number of attention heads (4)
        num_layers: Number of encoder blocks (4)
        d_ff: Feed-forward inner dimension (512)
        num_classes: Number of output classes
        max_len: Maximum sequence length
        dropout: Dropout rate
        pooling: 'cls' for [CLS] token or 'mean' for mean pooling
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        d_ff: int = 512,
        num_classes: int = 10,
        max_len: int = 256,
        dropout: float = 0.1,
        pooling: str = "mean",
        pad_idx: int = 0,
    ):
        super().__init__()

        self.d_model = d_model
        self.pooling = pooling
        self.pad_idx = pad_idx

        # Token embedding + positional encoding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)

        # Transformer encoder stack
        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm (for pre-norm architecture)
        self.final_norm = nn.LayerNorm(d_model)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])

    def _create_padding_mask(self, input_ids):
        """Create mask to ignore padding tokens in attention."""
        # (batch, seq) → (batch, 1, 1, seq)
        return (input_ids != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def forward(self, input_ids, return_attention=False):
        """
        Args:
            input_ids: (batch, seq_len) — tokenized input
            return_attention: If True, return attention weights from all layers

        Returns:
            logits: (batch, num_classes)
            attn_weights: list of (batch, heads, seq, seq) if return_attention
        """
        mask = self._create_padding_mask(input_ids)

        # Embed + scale + position
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        # Pass through encoder blocks
        all_attn_weights = []
        for block in self.encoder_blocks:
            x, attn_w = block(x, mask)
            if return_attention:
                all_attn_weights.append(attn_w)

        x = self.final_norm(x)

        # Pooling
        if self.pooling == "cls":
            # Use first token as representation
            pooled = x[:, 0, :]
        else:
            # Mean pooling (ignore padding)
            padding_mask = (input_ids != self.pad_idx).unsqueeze(-1).float()
            pooled = (x * padding_mask).sum(dim=1) / padding_mask.sum(dim=1).clamp(min=1)

        logits = self.classifier(pooled)

        if return_attention:
            return logits, all_attn_weights
        return logits

    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Model factory ────────────────────────────────────────────────

def build_model(config: dict) -> TransformerClassifier:
    """Build model from config dict."""
    return TransformerClassifier(
        vocab_size=config["vocab_size"],
        d_model=config.get("d_model", 256),
        num_heads=config.get("num_heads", 4),
        num_layers=config.get("num_layers", 4),
        d_ff=config.get("d_ff", 512),
        num_classes=config["num_classes"],
        max_len=config.get("max_len", 256),
        dropout=config.get("dropout", 0.1),
        pooling=config.get("pooling", "mean"),
        pad_idx=config.get("pad_idx", 0),
    )
