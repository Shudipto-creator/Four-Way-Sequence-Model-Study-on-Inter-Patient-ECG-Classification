"""Measure supplemental model training cost at every registered context length."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from ecgstudy.supplemental import (
    build_supplemental_dataset,
    build_supplemental_loader,
    build_supplemental_model_for_context,
    load_supplemental_context,
    supplemental_context_keys,
    supplemental_reference_window,
    gate_report_path,
    read_supplemental_gate,
    supplemental_capacity_inventory,
    write_supplemental_gate,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import get_hardware_info, set_seed, sha256_file, utc_timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    g2_capacity_sha256 = sha256_file(gate_report_path(context, "G2_capacity"))
    g3_overfit_sha256 = sha256_file(gate_report_path(context, "G3_overfit"))

    base = context["base_config"]
    train_cfg = base["training"]
    data_cfg = base["data"]["mitbih"]
    micro_batch = int(train_cfg.get("micro_batch_size", 32))
    effective_batch = int(train_cfg.get("effective_batch_size", 128))
    accumulation = max(1, int(np.ceil(effective_batch / micro_batch)))
    normal_cap = int(data_cfg.get("epoch_cap_n", 20000))
    seed = int(context["seeds"][0])
    inventory = supplemental_capacity_inventory(context)
    reference_lr = float(context["learning_rate_grid"][1])
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Supplemental G4 requires CUDA timing and GPU memory measurements on the target training GPU."
        )
    device = torch.device("cuda")
    contexts_by_model = {
        model_name: supplemental_context_keys(context, model_name)
        for model_name in context["models"]
    }
    loader_windows_by_model = {
        model_name: {
            key: supplemental_reference_window(context, model_name, key)
            for key in contexts_by_model[model_name]
        }
        for model_name in context["models"]
    }
    measurements = {name: {} for name in context["models"]}

    for model_name in context["models"]:
        for context_key in contexts_by_model[model_name]:
            window = loader_windows_by_model[model_name][context_key]
            set_seed(seed)
            train_ds = build_supplemental_dataset(
                context, model_name, "train", window
            )
            validation_ds = build_supplemental_dataset(
                context, model_name, "validation", window
            )
            train_loader = build_supplemental_loader(
                train_ds, base, shuffle=True, seed=seed
            )
            validation_loader = build_supplemental_loader(
                validation_ds, base, shuffle=False, seed=seed
            )
            model = build_supplemental_model_for_context(context, model_name)
            weights = inverse_frequency_weights(
                train_ds.labels,
                len(context["primary_classes"]),
                float(train_cfg.get("class_weight_clip", 20.0)),
                normal_cap=normal_cap,
            )
            result = {
                "status": "not_measured",
                "model_name": str(model.model_name),
                "trainable_parameters": inventory[model_name]["trainable_parameters"],
                "uses_waveform": inventory[model_name]["uses_waveform"],
                "uses_rr_features": inventory[model_name]["uses_rr_features"],
                "window_seconds": (
                    None if context_key == "context_independent" else float(window)
                ),
                "context_key": context_key,
                "context_behavior": (
                    "context_invariant"
                    if context_key == "context_independent"
                    else "context_dependent"
                ),
                "seed": seed,
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                trainer = Trainer(
                    model,
                    learning_rate=reference_lr,
                    weight_decay=float(train_cfg["weight_decay"]),
                    class_weights=weights,
                    gradient_clip=float(train_cfg["gradient_clip_norm"]),
                    accumulation_steps=accumulation,
                    warmup_fraction=float(train_cfg["warmup_fraction"]),
                    precision=str(train_cfg.get("mixed_precision", "auto")),
                )
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(trainer.device)
                fit = trainer.fit(
                    train_loader,
                    validation_loader,
                    epochs=1,
                    patience=1,
                    checkpoint_path=None,
                )
                peak_allocated = (
                    float(torch.cuda.max_memory_allocated(trainer.device) / (1024.0 ** 2))
                    if trainer.device.type == "cuda" else None
                )
                result.update({
                    "status": "completed",
                    "epoch_time_s": float(fit["mean_epoch_time_s"]),
                    "train_epoch_time_s": float(fit["mean_train_epoch_time_s"]),
                    "train_samples_per_epoch": float(fit["mean_samples_per_epoch"]),
                    "train_throughput_sps": float(fit["mean_train_throughput_sps"]),
                    "train_time_s": float(fit["train_time_s"]),
                    "peak_allocated_mb": peak_allocated,
                    "precision_mode": fit["precision_mode"],
                    "validation_macro_f1": float(fit["best_val_macro_f1"]),
                })
            except torch.cuda.OutOfMemoryError as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                result.update({
                    "status": "oom",
                    "reason": str(exc).splitlines()[0][:500],
                    "peak_allocated_mb": None,
                })
            measurements[model_name][context_key] = result
            print(model_name, context_key, result)
            del model
            if "trainer" in locals():
                del trainer

    report = {
        "status": "measured_not_approved",
        "timestamp": utc_timestamp(),
        "g2_capacity_sha256": g2_capacity_sha256,
        "g3_overfit_sha256": g3_overfit_sha256,
        "windows_seconds": list(context["windows_seconds"]),
        "models": list(context["models"]),
        "contexts_by_model": contexts_by_model,
        "loader_windows_by_model": loader_windows_by_model,
        "learning_rate_selection_key_by_model": {
            name: (
                "context_independent"
                if name in context["context_independent_models"]
                else format(float(context["supplemental_config"]["learning_rate_selection_window_seconds"]), "g")
            )
            for name in context["models"]
        },
        "seed": seed,
        "maximum_epochs_assumed": int(train_cfg["max_epochs"]),
        "effective_batch_size": effective_batch,
        "micro_batch_size": micro_batch,
        "accumulation_steps": accumulation,
        "learning_rate_used_for_timing": reference_lr,
        "learning_rate_selection_window_seconds": float(
            context["supplemental_config"]["learning_rate_selection_window_seconds"]
        ),
        "learning_rate_grid": list(context["learning_rate_grid"]),
        "parameter_inventory": inventory,
        "window_measurements": measurements,
        "test_records_touched": False,
        "hardware": get_hardware_info(),
        "notes": (
            "One full training and validation epoch was measured for every unique fitted "
            "supplemental condition. RR only is measured once because it receives no waveform "
            "and is context invariant. A human must review measured GPU memory and runtime "
            "before separate compute approval is written."
        ),
    }
    path = write_supplemental_gate(context, "G4_compute", report)
    print({"status": report["status"], "gate": str(path), "measurements": measurements})


if __name__ == "__main__":
    main()
