"""Supplemental CNN and annotation-derived RR benchmark controls."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ecgstudy.models.readout import ClassificationHead, SequenceReadout


RR_FEATURE_DIM = 9
SUPPLEMENTAL_MODEL_NAMES = ("multiscale_cnn", "multiscale_cnn_rr", "rr_only")


class MultiScaleConvEncoder(nn.Module):
    """Parallel temporal receptive fields followed by residual convolution blocks."""

    def __init__(
        self,
        input_channels: int = 1,
        d_model: int = 128,
        patch_size: int = 8,
        branch_channels: int = 32,
        kernels: tuple[int, ...] = (7, 15, 31),
        residual_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if input_channels < 1 or d_model < 8 or patch_size < 1:
            raise ValueError("Invalid multi scale CNN input or width configuration.")
        if d_model % 8:
            raise ValueError("d_model must be divisible by eight for GroupNorm.")
        if branch_channels < 8 or branch_channels % 8:
            raise ValueError("branch_channels must be at least eight and divisible by eight.")
        if not kernels or any(kernel < 3 or kernel % 2 == 0 for kernel in kernels):
            raise ValueError("CNN branch kernels must be odd integers of at least three.")
        if residual_layers < 1:
            raise ValueError("The multi scale CNN needs at least one residual layer.")

        self.patch_size = int(patch_size)
        self.branch_kernels = tuple(int(k) for k in kernels)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    input_channels,
                    branch_channels,
                    kernel_size=kernel,
                    stride=patch_size,
                    padding=kernel // 2,
                    bias=False,
                ),
                nn.GroupNorm(8, branch_channels),
                nn.GELU(),
            )
            for kernel in self.branch_kernels
        ])
        joined_channels = branch_channels * len(self.branch_kernels)
        self.fusion = nn.Sequential(
            nn.Conv1d(joined_channels, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.residual_blocks = nn.ModuleList([
            _ConvResidualBlock(d_model, dilation=2 ** index, dropout=dropout)
            for index in range(residual_layers)
        ])
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("CNN waveform input must have shape [batch, channels, samples].")
        features = torch.cat([branch(x) for branch in self.branches], dim=1)
        features = self.fusion(features)
        for block in self.residual_blocks:
            features = block(features)
        return self.output_norm(features.transpose(1, 2))


class _ConvResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        kernel_size = 5
        padding = dilation * (kernel_size - 1) // 2
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class _RRFeatureEncoder(nn.Module):
    def __init__(self, feature_dim: int = RR_FEATURE_DIM, dropout: float = 0.1):
        super().__init__()
        if feature_dim != RR_FEATURE_DIM:
            raise ValueError(f"RR input schema must contain exactly {RR_FEATURE_DIM} features.")
        self.network = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

    def forward(self, rr_features: torch.Tensor) -> torch.Tensor:
        if rr_features.ndim != 2 or rr_features.shape[1] != RR_FEATURE_DIM:
            raise ValueError(
                f"RR input must have shape [batch, {RR_FEATURE_DIM}], "
                f"received {tuple(rr_features.shape)}."
            )
        if not torch.isfinite(rr_features).all():
            raise ValueError("RR input contains non finite values.")
        if not torch.all(torch.isin(rr_features[:, -3:], rr_features.new_tensor([0.0, 1.0]))):
            raise ValueError("RR validity masks must contain only zero or one.")
        return self.network(rr_features)


class MultiScaleCNNClassifier(nn.Module):
    """Waveform only multi scale convolutional control."""

    def __init__(
        self,
        d_model: int = 128,
        patch_size: int = 8,
        dropout: float = 0.1,
        num_classes: int = 4,
        input_channels: int = 1,
        branch_channels: int = 32,
        kernels: tuple[int, ...] = (7, 15, 31),
        residual_layers: int = 2,
    ):
        super().__init__()
        if num_classes != 4:
            raise ValueError("The supplemental MIT BIH control uses the registered four class task.")
        self.encoder = MultiScaleConvEncoder(
            input_channels=input_channels,
            d_model=d_model,
            patch_size=patch_size,
            branch_channels=branch_channels,
            kernels=kernels,
            residual_layers=residual_layers,
            dropout=dropout,
        )
        self.readout = SequenceReadout(d_model, patch_size, "center_plus_global")
        self.head = ClassificationHead(self.readout.output_dim, num_classes, dropout)
        self.model_name = "MultiScaleCNN"
        self.mamba_impl = "not_applicable"
        self.attn_impl = "not_applicable"

    def forward(
        self,
        x: torch.Tensor,
        center_sample: torch.Tensor | int | None = None,
        rr_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if rr_features is not None:
            raise ValueError("The waveform only CNN control must not receive RR features.")
        encoded = self.encoder(x)
        representation = self.readout(
            encoded, input_length=x.shape[-1], center_sample=center_sample
        )
        return self.head(representation)


class MultiScaleCNNRRClassifier(nn.Module):
    """Multi scale waveform encoder with a separate RR fusion branch."""

    def __init__(
        self,
        d_model: int = 128,
        patch_size: int = 8,
        dropout: float = 0.1,
        num_classes: int = 4,
        input_channels: int = 1,
        branch_channels: int = 32,
        kernels: tuple[int, ...] = (7, 15, 31),
        residual_layers: int = 2,
    ):
        super().__init__()
        if num_classes != 4:
            raise ValueError("The supplemental MIT BIH control uses the registered four class task.")
        self.encoder = MultiScaleConvEncoder(
            input_channels=input_channels,
            d_model=d_model,
            patch_size=patch_size,
            branch_channels=branch_channels,
            kernels=kernels,
            residual_layers=residual_layers,
            dropout=dropout,
        )
        self.readout = SequenceReadout(d_model, patch_size, "center_plus_global")
        self.rr_encoder = _RRFeatureEncoder(dropout=dropout)
        self.fusion_head = nn.Sequential(
            nn.Linear(self.readout.output_dim + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.model_name = "MultiScaleCNN+RR"
        self.mamba_impl = "not_applicable"
        self.attn_impl = "not_applicable"

    def forward(
        self,
        x: torch.Tensor,
        center_sample: torch.Tensor | int | None = None,
        rr_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if rr_features is None:
            raise ValueError("The waveform plus RR control requires RR features.")
        encoded = self.encoder(x)
        waveform_representation = self.readout(
            encoded, input_length=x.shape[-1], center_sample=center_sample
        )
        rr_representation = self.rr_encoder(rr_features)
        if waveform_representation.shape[0] != rr_representation.shape[0]:
            raise ValueError("Waveform and RR batch sizes do not match.")
        return self.fusion_head(
            torch.cat([waveform_representation, rr_representation], dim=1)
        )


class RROnlyClassifier(nn.Module):
    """Diagnostic RR feature model that receives no waveform samples."""

    def __init__(
        self,
        dropout: float = 0.1,
        num_classes: int = 4,
    ):
        super().__init__()
        if num_classes != 4:
            raise ValueError("The supplemental MIT BIH control uses the registered four class task.")
        self.encoder = _RRFeatureEncoder(dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.model_name = "RROnly"
        self.mamba_impl = "not_applicable"
        self.attn_impl = "not_applicable"

    def forward(
        self,
        x: torch.Tensor,
        center_sample: torch.Tensor | int | None = None,
        rr_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if rr_features is None:
            raise ValueError("The RR only diagnostic model requires RR features.")
        return self.head(self.encoder(rr_features))


def build_supplemental_model(
    name: str,
    config: dict[str, Any] | None = None,
    input_channels: int = 1,
    num_classes: int = 4,
) -> nn.Module:
    """Build a supplemental baseline without registering it as a primary model family."""
    cfg = (config or {}).get("model", config or {})
    args = cfg.get("supplemental", {})
    model_name = str(name).lower().replace("-", "_")
    common = {
        "d_model": int(args.get("d_model", cfg.get("d_model", 128))),
        "patch_size": int(args.get("patch_size", cfg.get("patch_size", 8))),
        "dropout": float(args.get("dropout", cfg.get("dropout", 0.1))),
        "num_classes": int(num_classes),
        "input_channels": int(input_channels),
        "branch_channels": int(args.get("branch_channels", cfg.get("branch_channels", 32))),
        "kernels": tuple(int(v) for v in args.get("kernels", cfg.get("kernels", (7, 15, 31)))),
        "residual_layers": int(args.get("residual_layers", cfg.get("residual_layers", 2))),
    }
    if model_name in {"multiscale_cnn", "cnn"}:
        return MultiScaleCNNClassifier(**common)
    if model_name in {"multiscale_cnn_rr", "cnn_rr", "waveform_rr"}:
        return MultiScaleCNNRRClassifier(**common)
    if model_name in {"rr_only", "rr"}:
        return RROnlyClassifier(
            dropout=common["dropout"],
            num_classes=common["num_classes"],
        )
    raise ValueError(
        f"Unknown supplemental model {name!r}. Available: {SUPPLEMENTAL_MODEL_NAMES}"
    )
