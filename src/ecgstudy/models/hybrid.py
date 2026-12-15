"""Per-token gated BiMamba plus local and global-summary attention hybrid."""
from __future__ import annotations
import torch
from torch import nn
from ecgstudy.models.local_attention import LocalAttention, SummaryAttention
from ecgstudy.models.mamba import BidirectionalMambaMixer

class GatedMambaAttentionBlock(nn.Module):
    """Mix state-space and attention features with a learned token-wise gate."""
    def __init__(
        self, d_model: int = 128, d_state: int = 16, d_conv: int = 4,
        mamba_expand: float = 1.0, attention_dim: int = 32, attention_heads: int = 4,
        local_radius: int = 16, summary_tokens: int = 32, summary_pool: str = "mean",
        gate: str = "per_channel", dropout: float = 0.1, implementation: str = "auto",
        variant: str = "full",
    ):
        super().__init__()
        if gate not in {"per_channel", "scalar"}:
            raise ValueError("gate must be per_channel or scalar")
        if variant not in {"full", "local_only", "summary_only", "no_gate", "mamba_only", "attention_only"}:
            raise ValueError(f"Unknown hybrid variant: {variant}")
        self.variant = variant
        self.norm = nn.LayerNorm(d_model)
        self.mamba = BidirectionalMambaMixer(
            d_model, d_state, d_conv, mamba_expand, implementation, bidirectional=True
        )
        self.local = LocalAttention(d_model, attention_dim, attention_heads, local_radius)
        self.summary = SummaryAttention(
            d_model, attention_dim, attention_heads, summary_tokens, summary_pool
        )
        self.attention_projection = nn.Linear(2 * attention_dim, d_model)
        gate_width = d_model if gate == "per_channel" else 1
        self.gate_projection = nn.Linear(2 * d_model, gate_width)
        nn.init.zeros_(self.gate_projection.bias)
        self.dropout = nn.Dropout(dropout)
        self.mamba_impl = self.mamba.implementation

    def forward(self, x, return_aux: bool = False):
        normalized = self.norm(x)
        mamba_features = self.mamba(normalized)
        local_features = self.local(normalized)
        summary_features = self.summary(normalized)
        if self.variant == "mamba_only":
            attention_features = torch.zeros_like(mamba_features)
            gate = torch.ones_like(mamba_features[..., :1])
            mixed = mamba_features
        else:
            if self.variant == "local_only":
                attention_features = self.attention_projection(
                    torch.cat([local_features, torch.zeros_like(summary_features)], dim=-1)
                )
            elif self.variant == "summary_only":
                attention_features = self.attention_projection(
                    torch.cat([torch.zeros_like(local_features), summary_features], dim=-1)
                )
            else:
                attention_features = self.attention_projection(
                    torch.cat([local_features, summary_features], dim=-1)
                )
            if self.variant == "attention_only":
                gate = torch.zeros_like(mamba_features[..., :1])
                mixed = attention_features
            elif self.variant == "no_gate":
                gate = torch.full_like(mamba_features[..., :1], 0.5)
                mixed = 0.5 * mamba_features + 0.5 * attention_features
            else:
                gate = torch.sigmoid(
                    self.gate_projection(torch.cat([mamba_features, attention_features], dim=-1))
                )
                mixed = gate * mamba_features + (1.0 - gate) * attention_features
        output = x + self.dropout(mixed)
        if return_aux:
            return output, {
                "gate": gate.detach(),
                "mamba_features": mamba_features.detach(),
                "attention_features": attention_features.detach(),
                "mamba_impl": self.mamba_impl,
            }
        return output

class HybridEncoder(nn.Module):
    def __init__(
        self, d_model: int = 128, layers: int = 3, d_state: int = 16,
        d_conv: int = 4, mamba_expand: float = 1.0, attention_dim: int = 32,
        attention_heads: int = 4, local_radius: int = 16, summary_tokens: int = 32,
        summary_pool: str = "mean", gate: str = "per_channel", dropout: float = 0.1,
        implementation: str = "auto", variant: str = "full",
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            GatedMambaAttentionBlock(
                d_model, d_state, d_conv, mamba_expand, attention_dim, attention_heads,
                local_radius, summary_tokens, summary_pool, gate, dropout, implementation, variant
            ) for _ in range(layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.mamba_impl = self.blocks[0].mamba_impl if self.blocks else "fallback"

    def forward(self, x, return_aux: bool = False):
        gate_values = []
        for block in self.blocks:
            if return_aux:
                x, aux = block(x, return_aux=True)
                gate_values.append(aux["gate"])
            else:
                x = block(x)
        x = self.final_norm(x)
        if return_aux:
            return x, {"gate_values": gate_values, "mamba_impl": self.mamba_impl}
        return x
