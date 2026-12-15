"""Pre-norm Transformer encoder with naive and fused scaled-dot-product attention."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

def sinusoidal_encoding(length: int, d_model: int, device, dtype) -> torch.Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
                    * (-math.log(10000.0) / d_model))
    encoding = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(positions * div)
    if d_model > 1:
        encoding[:, 1::2] = torch.cos(positions * div[:encoding[:, 1::2].shape[1]])
    return encoding.to(dtype=dtype).unsqueeze(0)

def naive_scaled_dot_product_attention(q, k, v, dropout_p: float = 0.0, training: bool = False):
    """Reference attention implementation; materializes the full attention matrix."""
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    if dropout_p and training:
        weights = F.dropout(weights, p=dropout_p, training=True)
    return torch.matmul(weights, v)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float = 0.1, backend: str = "sdpa"):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by the number of heads")
        if backend not in {"naive", "sdpa"}:
            raise ValueError("backend must be naive or sdpa")
        self.d_model, self.heads, self.head_dim = d_model, heads, d_model // heads
        self.backend = backend
        self.dropout_p = float(dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x, return_attention: bool = False):
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = [value.transpose(1, 2) for value in (q, k, v)]
        if self.backend == "naive" or return_attention:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = torch.softmax(scores, dim=-1)
            output = torch.matmul(self.attn_dropout(weights), v)
        else:
            output = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0
            )
            weights = None
        output = output.transpose(1, 2).contiguous().view(batch, length, self.d_model)
        output = self.output(output)
        if return_attention:
            return output, weights
        return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, ffn_multiplier: int = 4, dropout: float = 0.1, backend: str = "sdpa"):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, heads, dropout, backend)
        hidden = d_model * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attention: bool = False):
        if return_attention:
            attended, weights = self.attention(self.norm1(x), return_attention=True)
        else:
            attended = self.attention(self.norm1(x))
            weights = None
        x = x + self.dropout(attended)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        if return_attention:
            return x, weights
        return x

class TransformerEncoder(nn.Module):
    def __init__(
        self, d_model: int = 128, layers: int = 3, heads: int = 4,
        ffn_multiplier: int = 4, dropout: float = 0.1, backend: str = "sdpa",
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, heads, ffn_multiplier, dropout, backend)
            for _ in range(layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, return_aux: bool = False):
        x = x + sinusoidal_encoding(x.shape[1], x.shape[2], x.device, x.dtype)
        attention_maps = []
        for block in self.layers:
            if return_aux:
                x, weights = block(x, return_attention=True)
                attention_maps.append(weights.detach())
            else:
                x = block(x)
        x = self.final_norm(x)
        if return_aux:
            return x, {"attention_maps": attention_maps}
        return x
