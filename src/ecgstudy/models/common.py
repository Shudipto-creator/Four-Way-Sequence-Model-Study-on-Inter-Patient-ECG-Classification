"""Common classifier wrapper to keep data path and readout identical."""
from __future__ import annotations
import torch
from torch import nn
from ecgstudy.models.readout import ClassificationHead, SequenceReadout
from ecgstudy.models.stem import PatchStem

class ECGSequenceClassifier(nn.Module):
    def __init__(
        self, stem: PatchStem, encoder: nn.Module, d_model: int, num_classes: int,
        dropout: float = 0.1, readout_mode: str = "center_plus_global",
    ):
        super().__init__()
        self.stem = stem
        self.encoder = encoder
        self.readout = SequenceReadout(d_model, stem.patch_size, readout_mode)
        self.head = ClassificationHead(self.readout.output_dim, num_classes, dropout)
        self.model_name = "unknown"

    def forward(
        self, x: torch.Tensor, center_sample: torch.Tensor | int | None = None,
        return_aux: bool = False,
    ):
        tokens = self.stem(x)
        if return_aux:
            encoded, aux = self.encoder(tokens, return_aux=True)
        else:
            encoded = self.encoder(tokens)
            aux = {}
        representation = self.readout(encoded, input_length=x.shape[-1], center_sample=center_sample)
        logits = self.head(representation)
        if return_aux:
            aux = dict(aux)
            aux["encoded"] = encoded
            return logits, aux
        return logits
