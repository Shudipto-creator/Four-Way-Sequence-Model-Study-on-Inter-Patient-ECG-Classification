"""Shared center-aware, global, and query-token readouts."""
from __future__ import annotations
import torch
from torch import nn

class SequenceReadout(nn.Module):
    """Read sequence tokens without diluting the annotated center beat."""
    def __init__(self, d_model: int, patch_size: int = 8, mode: str = "center_plus_global"):
        super().__init__()
        if mode not in {"center_plus_global", "center", "global", "query"}:
            raise ValueError(f"Unknown readout mode: {mode}")
        self.d_model = int(d_model)
        self.patch_size = int(patch_size)
        self.mode = mode
        self.output_dim = 2 * d_model if mode == "center_plus_global" else d_model

    def forward(
        self, tokens: torch.Tensor, input_length: int,
        center_sample: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        batch, token_count, width = tokens.shape
        if center_sample is None:
            center = torch.full(
                (batch,), input_length // 2, dtype=torch.long, device=tokens.device
            )
        elif isinstance(center_sample, int):
            center = torch.full((batch,), center_sample, dtype=torch.long, device=tokens.device)
        else:
            center = center_sample.to(device=tokens.device, dtype=torch.long).reshape(-1)
            if center.numel() == 1 and batch > 1:
                center = center.expand(batch)
            if center.numel() != batch:
                raise ValueError("center_sample must be an integer or one value per sample")
        token_center = torch.div(center, self.patch_size, rounding_mode="floor")
        token_center = token_center.clamp(0, token_count - 1)
        offsets = torch.tensor([-1, 0, 1], device=tokens.device)
        indices = (token_center[:, None] + offsets[None, :]).clamp(0, token_count - 1)
        center_tokens = tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, width)).mean(dim=1)
        if self.mode in {"center", "query"}:
            return center_tokens
        global_mean = tokens.mean(dim=1)
        if self.mode == "global":
            return global_mean
        return torch.cat([center_tokens, global_mean], dim=-1)

class ClassificationHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout(self.norm(x)))
