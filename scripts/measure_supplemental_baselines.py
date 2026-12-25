"""Measure the separate CNN and RR controls without touching the held out test split."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.models.supplemental import build_supplemental_model
from ecgstudy.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    SUPPLEMENTAL_WAVEFORM_MODELS,
    SUPPLEMENTAL_WINDOWS,
    SUPPLEMENTAL_CONTEXT_KEYS,
    SUPPLEMENTAL_LR_SELECTION_KEYS,
    build_supplemental_datasets,
    build_supplemental_loaders,
    validate_rr_feature_artifacts,
)
from ecgstudy.train import Trainer
from ecgstudy.utils import (
    get_git_commit,
    get_hardware_info,
    load_yaml,
    set_seed,
    sha256_file,
    utc_timestamp,
    write_json_atomic,
)


def _measure_one(config, config_path, index_path, rr_artifacts, model_name, window, seed):
    datasets, input_provenance = build_supplemental_datasets(
        config, index_path, rr_artifacts, model_name, window,
        split_names=("train", "validation"),
    )
    loaders, class_weights, loader_info = build_supplemental_loaders(
        config, datasets, seed
    )
    set_seed(seed)
    model = build_supplemental_model(
        model_name, config, num_classes=len(datasets["train"].class_names)
    )
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )
    training_cfg = config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError(
            "G5 approval requires an actual CUDA measurement. Run this gate on the target GPU."
        )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    trainer = Trainer(
        model,
        learning_rate=float(training_cfg["learning_rate_grid"][1]),
        weight_decay=float(training_cfg["weight_decay"]),
        class_weights=class_weights,
        gradient_clip=float(training_cfg["gradient_clip_norm"]),
        accumulation_steps=loader_info["accumulation_steps"],
        warmup_fraction=float(training_cfg["warmup_fraction"]),
        precision=str(training_cfg.get("mixed_precision", "auto")),
    )
    fitted = trainer.fit(
        loaders["train"],
        loaders["validation"],
        epochs=1,
        patience=1,
        checkpoint_path=None,
    )
    torch.cuda.synchronize(device)
    peak_memory = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    return {
        "status": "completed",
        "model": model_name,
        "window_seconds": float(window),
        "seed": int(seed),
        "parameters": int(parameter_count),
        "epoch_time_s": float(fitted["mean_epoch_time_s"]),
        "train_epoch_time_s": float(fitted["mean_train_epoch_time_s"]),
        "train_time_s": float(fitted["train_time_s"]),
        "train_samples_per_epoch": float(fitted["mean_samples_per_epoch"]),
        "train_throughput_sps": float(fitted["mean_train_throughput_sps"]),
        "peak_allocated_mb": peak_memory,
        "precision_mode": fitted["precision_mode"],
        "validation_macro_f1": float(fitted["best_val_macro_f1"]),
        "input_provenance": input_provenance,
        "loader": loader_info,
        "test_records_touched": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default="results/gates/G5_supplemental_compute.json",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    if tuple(config["data"]["mitbih"]["primary_classes"]) != ("N", "S", "V", "F"):
        raise ValueError("G5 requires the registered four class N, S, V, F task.")
    if tuple(SUPPLEMENTAL_WINDOWS) != (0.8, 3.0, 6.0, 12.0):
        raise RuntimeError("Supplemental context lengths differ from the registered plan.")

    protocol = str(config.get("protocol", "strict_subject"))
    processed_root = Path(config["paths"]["processed_data"])
    index_path = processed_root / f"mitbih_index_{protocol}.csv"
    g1 = validate_g1_data_approval(args.config, config, index_path)
    rr_artifacts = validate_rr_feature_artifacts(args.config, config, index_path)

    hardware = get_hardware_info()
    if not torch.cuda.is_available():
        raise RuntimeError("G5 must run on the intended CUDA training GPU, not CPU.")
    results = {
        "gate": "G5",
        "status": "measured_not_approved",
        "approved_tier": None,
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "config_sha256": sha256_file(args.config),
        "config_path": str(args.config),
        "protocol": protocol,
        "primary_classes": list(config["data"]["mitbih"]["primary_classes"]),
        "models": {},
        "window_measurements": {name: {} for name in SUPPLEMENTAL_MODEL_NAMES},
        "contexts_by_model": {
            name: list(keys) for name, keys in SUPPLEMENTAL_CONTEXT_KEYS.items()
        },
        "learning_rate_selection_key_by_model": dict(SUPPLEMENTAL_LR_SELECTION_KEYS),
        "windows_seconds": list(SUPPLEMENTAL_WINDOWS),
        "seed": int(args.seed),
        "hardware": hardware,
        "g1_approval_sha256": sha256_file(
            Path(config["paths"]["results"]) / "gates" / "G1_data_approval.json"
        ),
        "rr_feature_metadata_sha256": rr_artifacts["metadata_sha256"],
        "rr_feature_split_hashes": {
            split: item["sha256"] for split, item in rr_artifacts["split_artifacts"].items()
        },
        "rr_feature_semantics": {
            "scaler_fit_split": "train",
            "annotation_symbols_or_labels_used_as_features": False,
            "q_annotations_used_as_timing_landmarks": True,
            "uses_following_rr": True,
            "causal": False,
            "deployment_status": "oracle, offline, annotation assisted",
        },
        "train_records": list(g1.get("train_records", [])),
        "validation_records": list(g1.get("validation_records", [])),
        "test_records_touched": False,
        "timing_design": (
            "The two waveform controls are measured at every registered window. "
            "The RR only model is measured once at the three second reference because "
            "its input is independent of waveform context length."
        ),
    }

    for model_name in SUPPLEMENTAL_WAVEFORM_MODELS:
        for window in SUPPLEMENTAL_WINDOWS:
            result = _measure_one(
                config, args.config, index_path, rr_artifacts, model_name, window, args.seed
            )
            context_key = format(float(window), "g")
            results["window_measurements"][model_name][context_key] = result
            print(model_name, window, result)

    rr_result = _measure_one(
        config, args.config, index_path, rr_artifacts, "rr_only", 3.0, args.seed
    )
    rr_context_key = SUPPLEMENTAL_CONTEXT_KEYS["rr_only"][0]
    results["window_measurements"]["rr_only"][rr_context_key] = rr_result
    print("rr_only", 3.0, rr_result)

    for model_name in SUPPLEMENTAL_MODEL_NAMES:
        reference_key = SUPPLEMENTAL_LR_SELECTION_KEYS[model_name]
        reference = results["window_measurements"][model_name][reference_key]
        results["models"][model_name] = reference

    target = Path(args.output)
    write_json_atomic(target, results)
    print(json.dumps({
        "status": results["status"],
        "models": list(results["models"]),
        "window_measurements": {
            name: list(rows) for name, rows in results["window_measurements"].items()
        },
        "rr_feature_metadata_sha256": results["rr_feature_metadata_sha256"],
        "test_records_touched": results["test_records_touched"],
        "output": str(target),
    }, indent=2))
    print("Review the measured G5 budget, then approve it separately.")


if __name__ == "__main__":
    main()
