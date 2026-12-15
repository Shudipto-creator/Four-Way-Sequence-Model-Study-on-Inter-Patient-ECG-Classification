"""Linear-in-length local and pooled-summary attention paths."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

class LocalAttention(nn.Module):
    """Exact-radius attention using sliding windows, never an N by N mask."""
    def __init__(self, d_model: int, attention_dim: int = 32, heads: int = 4, radius: int = 16):
        super().__init__()
        if attention_dim % heads:
            raise ValueError("attention_dim must be divisible by heads")
        self.heads, self.head_dim, self.radius = heads, attention_dim // heads, radius
        self.qkv = nn.Linear(d_model, 3 * attention_dim)
        self.output = nn.Linear(attention_dim, attention_dim)

    def forward(self, x):
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        radius = self.radius
        window = 2 * radius + 1
        k_pad = F.pad(k, (0, 0, radius, radius))
        v_pad = F.pad(v, (0, 0, radius, radius))
        k_windows = k_pad.unfold(2, window, 1).permute(0, 1, 2, 4, 3)
        v_windows = v_pad.unfold(2, window, 1).permute(0, 1, 2, 4, 3)
        scores = torch.einsum("bhld,bhlwd->bhlw", q, k_windows) / math.sqrt(self.head_dim)
        positions = torch.arange(length, device=x.device).unsqueeze(1)
        offsets = torch.arange(-radius, radius + 1, device=x.device).unsqueeze(0)
        valid = (positions + offsets >= 0) & (positions + offsets < length)
        scores = scores.masked_fill(~valid.view(1, 1, length, window), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        output = torch.einsum("bhlw,bhlwd->bhld", weights, v_windows)
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.output(output)

class SummaryAttention(nn.Module):
    """Every token attends to a fixed number of pooled global summaries."""
    def __init__(
        self, d_model: int, attention_dim: int = 32, heads: int = 4,
        summary_tokens: int = 32, pool: str = "mean",
    ):
        super().__init__()
        if attention_dim % heads:
            raise ValueError("attention_dim must be divisible by heads")
        if pool not in {"mean", "max"}:
            raise ValueError("pool must be mean or max")
        self.heads, self.head_dim = heads, attention_dim // heads
        self.summary_tokens, self.pool = summary_tokens, pool
        self.query = nn.Linear(d_model, attention_dim)
        self.key_value = nn.Linear(d_model, 2 * attention_dim)
        self.output = nn.Linear(attention_dim, attention_dim)

    def forward(self, x):
        batch, length, _ = x.shape
        source = x.transpose(1, 2)
        if self.pool == "mean":
            pooled = F.adaptive_avg_pool1d(source, min(self.summary_tokens, length)).transpose(1, 2)
        else:
            pooled = F.adaptive_max_pool1d(source, min(self.summary_tokens, length)).transpose(1, 2)
        q = self.query(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        kv = self.key_value(pooled).view(
            batch, pooled.shape[1], 2, self.heads, self.head_dim
        )
        k, v = kv.unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(weights, v)
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.output(output)
