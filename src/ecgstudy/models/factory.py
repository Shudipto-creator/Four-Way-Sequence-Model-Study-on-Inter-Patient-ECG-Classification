"""Central model factory and parameter-count checks."""
from __future__ import annotations
from typing import Any
from torch import nn
from ecgstudy.models.common import ECGSequenceClassifier
from ecgstudy.models.hybrid import HybridEncoder
from ecgstudy.models.lstm import BiLSTMEncoder
from ecgstudy.models.mamba import MambaEncoder
from ecgstudy.models.stem import PatchStem
from ecgstudy.models.transformer import TransformerEncoder

def _model_section(config: dict[str, Any] | None) -> dict[str, Any]:
    if not config:
        return {}
    return config.get("model", config)

def build_model(
    name: str, config: dict[str, Any] | None = None,
    input_channels: int = 1, num_classes: int | None = None,
    readout_mode: str | None = None, variant: str = "full",
) -> ECGSequenceClassifier:
    """Build one model using a common patch stem, readout, and classification head."""
    cfg = _model_section(config)
    if num_classes is None:
        num_classes = int(cfg.get("num_classes", 5))
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    d_model = int(cfg.get("d_model", 128))
    patch = int(cfg.get("patch_size", cfg.get("patch", 8)))
    dropout = float(cfg.get("dropout", cfg.get("head_dropout", 0.1)))
    mode = readout_mode or cfg.get("readout", "center_plus_global")
    stem = PatchStem(input_channels, d_model, patch)
    key = name.lower().replace("-", "_")
    if key in {"lstm", "bilstm", "bi_lstm"}:
        args = cfg.get("lstm", {})
        encoder = BiLSTMEncoder(
            d_model, int(args.get("hidden_per_direction", 112)),
            int(args.get("layers", 2)), dropout,
        )
        model_name = "BiLSTM"
    elif key in {"transformer", "transformer_fused", "transformer_naive"}:
        args = cfg.get("transformer", {})
        backend = args.get("attention_backend", args.get("attn_impl", "sdpa"))
        if key.endswith("naive"):
            backend = "naive"
        encoder = TransformerEncoder(
            d_model, int(args.get("layers", 3)), int(args.get("heads", 4)),
            int(args.get("ffn_multiplier", args.get("ffn_mult", 4))), dropout, backend,
        )
        model_name = "Transformer-" + backend
    elif key in {"mamba", "bimamba"}:
        args = cfg.get("mamba", {})
        encoder = MambaEncoder(
            d_model, int(args.get("layers", args.get("blocks", 5))),
            int(args.get("d_state", 16)), int(args.get("d_conv", 4)),
            float(args.get("expand", 2.0)), dropout,
            str(args.get("implementation", "auto")),
            bool(args.get("bidirectional", cfg.get("bidirectional", True))),
        )
        model_name = "Mamba"
    elif key in {"hybrid", "gated_hybrid", "mamba_attention"}:
        args = cfg.get("hybrid", {})
        encoder = HybridEncoder(
            d_model, int(args.get("layers", args.get("blocks", 3))),
            int(args.get("d_state", 16)), int(args.get("d_conv", 4)),
            float(args.get("mamba_expand", 1.0)),
            int(args.get("attention_dim", 32)), int(args.get("attention_heads", 4)),
            int(args.get("local_radius", 16)), int(args.get("summary_tokens", 32)),
            str(args.get("summary_pool", "mean")), str(args.get("gate", "per_channel")),
            dropout, str(args.get("implementation", "auto")), variant,
            bool(args.get("bidirectional_mamba", True)),
        )
        model_name = f"Hybrid-{variant}"
    else:
        raise ValueError(f"Unknown model name: {name}")
    model = ECGSequenceClassifier(stem, encoder, d_model, num_classes, dropout, mode)
    model.model_name = model_name
    model.mamba_impl = getattr(encoder, "mamba_impl", "not_applicable")
    if "naive" in model_name.lower():
        model.attn_impl = "naive"
    elif "transformer" in model_name.lower():
        model.attn_impl = "sdpa"
    elif "hybrid" in model_name.lower():
        model.attn_impl = {
            "full": "local+summary",
            "local_only": "local",
            "summary_only": "summary",
            "no_gate": "local+summary",
            "mamba_only": "not_used",
            "attention_only": "local+summary",
        }[variant]
    else:
        model.attn_impl = "not_applicable"
    return model

def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel() for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def model_capacity_report(model: nn.Module, variant: str | None = None) -> dict[str, Any]:
    """Describe the exact instantiated model used by one recorded experiment."""
    parameters = list(model.parameters())
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    encoder = getattr(model, "encoder", None)
    encoder_variant = getattr(encoder, "variant", None)
    active_components = None

    blocks = getattr(encoder, "blocks", None)
    if blocks is not None and len(blocks) > 0 and hasattr(blocks[0], "mamba"):
        component_names = (
            "mamba", "local", "summary", "attention_projection", "gate_projection",
        )
        active_components = {}
        for name in component_names:
            presence = [
                getattr(block, name, None) is not None
                for block in blocks
            ]
            if len(set(presence)) != 1:
                raise RuntimeError(
                    f"Hybrid blocks disagree about active component {name!r}."
                )
            active_components[name] = presence[0]

    return {
        "model_name": str(getattr(model, "model_name", type(model).__name__)),
        "variant": str(variant if variant is not None else encoder_variant or "full"),
        "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
        "registered_parameters": int(sum(parameter.numel() for parameter in parameters)),
        "trainable_parameter_tensors": int(len(trainable)),
        "registered_parameter_tensors": int(len(parameters)),
        "active_components": active_components,
    }


def parameter_match_report(models: dict[str, nn.Module]) -> dict[str, Any]:
    counts = {name: count_parameters(model) for name, model in models.items()}
    if not counts:
        raise ValueError("At least one model is required")
    minimum, maximum = min(counts.values()), max(counts.values())
    return {
        "counts": counts,
        "minimum": minimum,
        "maximum": maximum,
        "max_to_min_ratio": maximum / minimum if minimum else float("inf"),
        "relative_spread": (maximum - minimum) / (sum(counts.values()) / len(counts)),
    }

def assert_parameter_match(
    models: dict[str, nn.Module], tolerance: float = 0.10, hard_limit: float = 0.20
) -> dict[str, Any]:
    report = parameter_match_report(models)
    spread = report["relative_spread"]
    if spread > hard_limit:
        raise AssertionError(
            f"Parameter spread {spread:.1%} exceeds hard limit {hard_limit:.1%}: {report['counts']}"
        )
    report["within_target_tolerance"] = spread <= tolerance
    return report
