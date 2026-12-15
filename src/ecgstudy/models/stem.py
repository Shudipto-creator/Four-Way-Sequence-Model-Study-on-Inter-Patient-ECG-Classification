"""Shared waveform-to-token patch embedding."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class PatchStem(nn.Module):
    """Conv1d patch embedding shared by every sequence model."""
    def __init__(self, input_channels: int = 1, d_model: int = 128, patch_size: int = 8):
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.patch_size = int(patch_size)
        self.projection = nn.Conv1d(
            input_channels, d_model, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input [batch, channels, samples], got {tuple(x.shape)}")
        remainder = x.shape[-1] % self.patch_size
        if remainder:
            x = F.pad(x, (0, self.patch_size - remainder), mode="replicate")
        tokens = self.projection(x).transpose(1, 2)
        return self.norm(tokens)
