"""Profile supplemental inference latency, memory and Conv1d/Linear MACs on validation data."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ecgstudy.profile_efficiency import measure_inference
from ecgstudy.supplemental import (
    build_supplemental_dataset,
    build_supplemental_loader,
    build_supplemental_model_for_context,
    load_supplemental_context,
    read_supplemental_gate,
    read_supplemental_g4_approval,
    read_supplemental_g4_approval,
    supplemental_context_keys,
    supplemental_reference_window,
    supplemental_root,
)
from ecgstudy.utils import get_hardware_info, sha256_file, utc_timestamp, write_json_atomic


MAC_OPERATOR_SCOPE = (
    "Conv1d and Linear multiply accumulates only. Excludes normalization, activation, "
    "pooling, residual addition, data movement and unsupported operators."
)


PROFILE_COLUMNS = [
    "model", "window_s", "context_behavior", "reference_window_s",
    "batch_size", "seed", "latency_ms_median",
    "latency_ms_iqr", "peak_allocated_mb", "macs_per_batch",
    "macs_per_example", "parameters", "git_commit", "timestamp",
    "mac_operator_scope", "data_split",
]


class _ForwardAdapter(nn.Module):
    def __init__(self, model: nn.Module, rr_features: torch.Tensor | None):
        super().__init__()
        self.model = model
        self.register_buffer("rr_features", rr_features, persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.rr_features is None:
            return self.model(waveform)
        return self.model(waveform, rr_features=self.rr_features)


def count_conv_linear_macs(
    model: nn.Module,
    waveform: torch.Tensor,
    rr_features: torch.Tensor | None = None,
) -> dict:
    """Count multiply-accumulates for Conv1d and Linear layers only."""
    total_macs = 0
    handles = []

    def conv_hook(module, _inputs, output):
        nonlocal total_macs
        if not torch.is_tensor(output):
            raise TypeError("Conv1d MAC hook expected a tensor output.")
        kernel_width = int(module.kernel_size[0])
        input_channels_per_group = int(module.in_channels // module.groups)
        total_macs += int(output.numel()) * input_channels_per_group * kernel_width

    def linear_hook(module, _inputs, output):
        nonlocal total_macs
        if not torch.is_tensor(output):
            raise TypeError("Linear MAC hook expected a tensor output.")
        total_macs += int(output.numel()) * int(module.in_features)

    for module in model.modules():
        if isinstance(module, nn.Conv1d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    try:
        adapter = _ForwardAdapter(model, rr_features)
        with torch.inference_mode():
            _ = adapter(waveform)
    finally:
        for handle in handles:
            handle.remove()

    batch_size = int(waveform.shape[0])
    if batch_size < 1 or total_macs <= 0:
        raise RuntimeError("MAC profiling did not observe any Conv1d or Linear operations.")
    return {
        "macs_per_batch": int(total_macs),
        "macs_per_example": float(total_macs / batch_size),
        "operator_scope": MAC_OPERATOR_SCOPE,
    }


def _atomic_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    read_supplemental_gate(
        context, "G4_approval",
        expected_status="approved_after_measured_budget_review",
    )

    base = context["base_config"]
    evaluation = base["evaluation"]
    seed = int(context["seeds"][0])
    root = supplemental_root(base)
    profile_dir = root / "profiling"
    output_csv = profile_dir / "inference.csv"
    output_json = profile_dir / "inference.json"
    if output_csv.exists() or output_json.exists():
        raise FileExistsError(
            f"Supplemental profiling output already exists under {profile_dir}. "
            "Inspect the earlier profile before replacing it."
        )

    rows = []
    for model_name in context["models"]:
        for context_key in supplemental_context_keys(context, model_name):
            window = supplemental_reference_window(context, model_name, context_key)
            context_behavior = (
                "context_invariant"
                if context_key == "context_independent"
                else "context_dependent"
            )
            run_label = (
                "context_independent"
                if context_key == "context_independent"
                else f"{window:g}s"
            )
            checkpoint_name = (
                f"supplemental_{model_name}_{run_label}_seed{seed}_{context['protocol']}.pt"
            )
            checkpoint_path = root / "checkpoints" / checkpoint_name
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Cannot profile {model_name} at {window:g}s. Missing checkpoint: {checkpoint_path}"
                )

            set_model = build_supplemental_model_for_context(context, model_name)
            if not torch.cuda.is_available():
                raise RuntimeError("Supplemental inference profiling requires the approved CUDA GPU.")
            device = torch.device("cuda")
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=True
            )
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ValueError(f"Invalid supplemental checkpoint: {checkpoint_path}")
            set_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            set_model.to(device).eval()

            validation_ds = build_supplemental_dataset(
                context, model_name, "validation", window
            )
            validation_loader = build_supplemental_loader(
                validation_ds, base, shuffle=False, seed=seed, batch_size=32
            )
            batch = next(iter(validation_loader))
            waveform, _targets, metadata = batch
            rr_all = metadata.get("rr_features")
            if model_name == "multiscale_cnn" and rr_all is not None:
                raise RuntimeError("Waveform only CNN unexpectedly received RR features.")
            if model_name != "multiscale_cnn" and rr_all is None:
                raise RuntimeError(f"{model_name} did not receive its registered RR inputs.")

            for batch_size in (1, 32):
                if waveform.shape[0] < batch_size:
                    raise ValueError(
                        f"Validation split has {waveform.shape[0]} examples in the first batch, "
                        f"but batch size {batch_size} is required."
                    )
                x = waveform[:batch_size].to(device)
                rr = rr_all[:batch_size].to(device) if rr_all is not None else None
                adapter = _ForwardAdapter(set_model, rr).to(device).eval()
                warmup = int(evaluation.get("latency_warmup", 20))
                runs = int(evaluation.get("latency_runs", 100))
                measured = measure_inference(
                    adapter, x, warmup=warmup, runs=runs, device=device
                )
                macs = count_conv_linear_macs(set_model, x, rr)
                parameter_count = int(sum(
                    parameter.numel() for parameter in set_model.parameters()
                    if parameter.requires_grad
                ))
                rows.append({
                    "model": model_name,
                    "window_s": context_key,
                    "context_behavior": context_behavior,
                    "reference_window_s": float(window),
                    "batch_size": batch_size,
                    "seed": seed,
                    "latency_ms_median": measured["latency_ms_median"],
                    "latency_ms_iqr": measured["latency_ms_iqr"],
                    "peak_allocated_mb": (
                        float(measured["peak_mem_mb"])
                        if np.isfinite(measured["peak_mem_mb"]) else ""
                    ),
                    "macs_per_batch": macs["macs_per_batch"],
                    "macs_per_example": macs["macs_per_example"],
                    "parameters": parameter_count,
                    "git_commit": context["git_commit"],
                    "timestamp": utc_timestamp(),
                    "mac_operator_scope": macs["operator_scope"],
                    "data_split": "validation",
                })
            del set_model

    frame = pd.DataFrame(rows, columns=PROFILE_COLUMNS)
    expected_rows = sum(
        len(supplemental_context_keys(context, model_name)) * 2
        for model_name in context["models"]
    )
    if len(frame) != expected_rows or frame.duplicated(["model", "window_s", "batch_size"]).any():
        raise RuntimeError("Supplemental inference profile matrix is incomplete or duplicated.")
    _atomic_frame(frame, output_csv)
    write_json_atomic(output_json, {
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "timestamp": utc_timestamp(),
        "data_split": "validation",
        "seed": seed,
        "rows": expected_rows,
        "contexts_by_model": {
            name: list(supplemental_context_keys(context, name))
            for name in context["models"]
        },
        "csv_sha256": sha256_file(output_csv),
        "learning_rate_selection_seed": seed,
        "mac_counter": "torch forward hooks on Conv1d and Linear modules",
        "mac_operator_scope": MAC_OPERATOR_SCOPE,
        "hardware": get_hardware_info(),
        "csv_file": str(output_csv),
    })
    print({"rows": expected_rows, "profile": str(output_csv)})


if __name__ == "__main__":
    main()
