"""Gated Mamba and attention encoder with truly reduced component ablations."""
from __future__ import annotations

import math

import torch
from torch import nn

from ecgstudy.models.local_attention import LocalAttention, SummaryAttention
from ecgstudy.models.mamba import BidirectionalMambaMixer


class GatedMambaAttentionBlock(nn.Module):
    """Mix active state space and attention paths with a learned token wise gate."""

    ALLOWED_VARIANTS = {
        "full", "local_only", "summary_only", "no_gate", "mamba_only", "attention_only",
    }

    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        mamba_expand: float = 1.0,
        attention_dim: int = 32,
        attention_heads: int = 4,
        local_radius: int = 16,
        summary_tokens: int = 32,
        summary_pool: str = "mean",
        gate: str = "per_channel",
        dropout: float = 0.1,
        implementation: str = "auto",
        variant: str = "full",
        bidirectional_mamba: bool = True,
    ):
        super().__init__()
        if gate not in {"per_channel", "scalar"}:
            raise ValueError("gate must be per_channel or scalar")
        if variant not in self.ALLOWED_VARIANTS:
            raise ValueError(f"Unknown hybrid variant: {variant}")

        self.variant = variant
        self.norm = nn.LayerNorm(d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.attention_dim = attention_dim

        # Construct only branches used by this variant. A disabled branch is
        # represented by None, so it has no parameters, optimizer state, or
        # misleading contribution to the reported parameter count.
        self.mamba = None if variant == "attention_only" else BidirectionalMambaMixer(
            d_model, d_state, d_conv, mamba_expand, implementation,
            bidirectional=bidirectional_mamba,
        )
        self.local = None if variant in {"summary_only", "mamba_only"} else LocalAttention(
            d_model, attention_dim, attention_heads, local_radius
        )
        self.summary = None if variant in {"local_only", "mamba_only"} else SummaryAttention(
            d_model, attention_dim, attention_heads, summary_tokens, summary_pool
        )

        if variant == "mamba_only":
            self.attention_projection = None
        elif variant in {"local_only", "summary_only"}:
            # Remove the inactive branch columns but retain the initialization
            # range that those active columns had in the full 2*attention_dim
            # projection. Otherwise halving fan-in would silently increase the
            # initial active-path scale.
            self.attention_projection = nn.Linear(attention_dim, d_model)
            bound = 1.0 / math.sqrt(2 * attention_dim)
            nn.init.uniform_(self.attention_projection.weight, -bound, bound)
            if self.attention_projection.bias is not None:
                nn.init.uniform_(self.attention_projection.bias, -bound, bound)
        else:
            self.attention_projection = nn.Linear(2 * attention_dim, d_model)

        self.gate_projection = None
        if variant in {"full", "local_only", "summary_only"}:
            gate_width = d_model if gate == "per_channel" else 1
            self.gate_projection = nn.Linear(2 * d_model, gate_width)
            nn.init.zeros_(self.gate_projection.bias)

        self.mamba_impl = (
            self.mamba.implementation if self.mamba is not None else "not_used"
        )

    def forward(self, x, return_aux: bool = False):
        normalized = self.norm(x)
        batch, length, _ = normalized.shape

        mamba_aux = {}
        if self.mamba is None:
            mamba_features = torch.zeros_like(x)
        elif return_aux:
            mamba_features, mamba_aux = self.mamba(normalized, return_aux=True)
        else:
            mamba_features = self.mamba(normalized)

        if self.variant == "mamba_only":
            attention_features = torch.zeros_like(x)
            gate = torch.ones((batch, length, 1), device=x.device, dtype=x.dtype)
            mixed = mamba_features
        else:
            local_features = (
                self.local(normalized)
                if self.local is not None
                else torch.zeros(
                    batch, length, self.attention_dim, device=x.device, dtype=x.dtype
                )
            )
            summary_features = (
                self.summary(normalized)
                if self.summary is not None
                else torch.zeros_like(local_features)
            )

            if self.variant == "local_only":
                attention_features = self.attention_projection(local_features)
            elif self.variant == "summary_only":
                attention_features = self.attention_projection(summary_features)
            else:
                attention_features = self.attention_projection(
                    torch.cat([local_features, summary_features], dim=-1)
                )

            if self.variant == "attention_only":
                gate = torch.zeros((batch, length, 1), device=x.device, dtype=x.dtype)
                mixed = attention_features
            elif self.variant == "no_gate":
                gate = torch.full((batch, length, 1), 0.5, device=x.device, dtype=x.dtype)
                mixed = 0.5 * mamba_features + 0.5 * attention_features
            else:
                gate = torch.sigmoid(
                    self.gate_projection(
                        torch.cat([mamba_features, attention_features], dim=-1)
                    )
                )
                mixed = gate * mamba_features + (1.0 - gate) * attention_features

        output = self.output_norm(x + self.dropout(mixed))
        if return_aux:
            return output, {
                "gate": gate.detach(),
                "mamba_features": mamba_features.detach(),
                "attention_features": attention_features.detach(),
                "mamba_delta": mamba_aux,
                "mamba_impl": self.mamba_impl,
            }
        return output


class HybridEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        mamba_expand: float = 1.0,
        attention_dim: int = 32,
        attention_heads: int = 4,
        local_radius: int = 16,
        summary_tokens: int = 32,
        summary_pool: str = "mean",
        gate: str = "per_channel",
        dropout: float = 0.1,
        implementation: str = "auto",
        variant: str = "full",
        bidirectional_mamba: bool = True,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError("HybridEncoder requires at least one layer")
        if variant not in GatedMambaAttentionBlock.ALLOWED_VARIANTS:
            raise ValueError(f"Unknown hybrid variant: {variant}")
        self.blocks = nn.ModuleList([
            GatedMambaAttentionBlock(
                d_model, d_state, d_conv, mamba_expand, attention_dim, attention_heads,
                local_radius, summary_tokens, summary_pool, gate, dropout, implementation,
                variant, bidirectional_mamba,
            )
            for _ in range(layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.variant = variant
        self.mamba_impl = self.blocks[0].mamba_impl

    def forward(self, x, return_aux: bool = False):
        gate_values = []
        delta_values = []
        for block in self.blocks:
            if return_aux:
                x, aux = block(x, return_aux=True)
                gate_values.append(aux["gate"])
                delta_values.append(aux.get("mamba_delta", {}))
            else:
                x = block(x)
        x = self.final_norm(x)
        if return_aux:
            return x, {
                "gate_values": gate_values,
                "delta_values": delta_values,
                "mamba_impl": self.mamba_impl,
            }
        return x
