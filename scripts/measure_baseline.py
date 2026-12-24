"""Measure one training epoch for all registered models and ECG window lengths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecgstudy.data.datasets import EpochCappedSampler, MITBIHWindowDataset
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.models.factory import build_model
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    get_git_commit,
    get_hardware_info,
    load_yaml,
    set_seed,
    sha256_file,
    utc_timestamp,
)


def require_gate(path: Path, name: str, commit: str, config_hash: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"{name} gate evidence is missing: {path}. Complete the prior gate first."
        )
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("git_commit") != commit:
        raise RuntimeError(f"{name} evidence belongs to another source revision.")
    if report.get("config_sha256") != config_hash:
        raise RuntimeError(f"{name} evidence belongs to another configuration.")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", default="results/gates/G4_compute_budget.json")
    parser.add_argument("--windows", nargs="+", type=float, default=[0.8, 3.0, 6.0, 12.0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.windows or any(value <= 0 for value in args.windows):
        raise ValueError("At least one positive window length is required.")
    windows = list(dict.fromkeys(float(value) for value in args.windows))

    config = load_yaml(args.config)
    commit = get_git_commit()
    config_hash = sha256_file(args.config)
    results_root = Path(config["paths"]["results"])
    gates_root = results_root / "gates"

    g1 = require_gate(
        gates_root / "G1_data_approval.json", "G1", commit, config_hash
    )
    g2 = require_gate(
        results_root / "metadata" / "parameter_match.json", "G2", commit, config_hash
    )
    g3 = require_gate(
        gates_root / "G3_single_batch_overfit.json", "G3", commit, config_hash
    )
    if g1.get("status") != "approved_after_data_review":
        raise RuntimeError("G1 data review has not been explicitly approved.")
    if g2.get("status") != "PASS":
        raise RuntimeError("G2 full model parameter matching has not passed.")
    if g3.get("status") != "PASS":
        raise RuntimeError("G3 single-batch overfit has not passed for all four models.")

    data_cfg = config["data"]["mitbih"]
    primary_classes = tuple(data_cfg["primary_classes"])
    train_cfg = config["training"]
    protocol = config.get("protocol", "strict_subject")
    split = resolve_mitbih_splits(
        protocol,
        load_validation_records(data_cfg["validation_records_file"]),
    )
    processed_root = Path(config["paths"]["processed_data"])
    index_path = processed_root / f"mitbih_index_{protocol}.csv"
    manifest_path = processed_root / f"manifest_{protocol}.json"
    if sha256_file(index_path) != g1.get("index_sha256"):
        raise RuntimeError("Processed index changed after G1 approval. Re-review G1.")
    if sha256_file(manifest_path) != g1.get("manifest_sha256"):
        raise RuntimeError("Preprocessing manifest changed after G1 approval. Re-review G1.")
    for split_name in ("train", "validation"):
        split_path = index_path.with_name(
            f"{index_path.stem}_{split_name}{index_path.suffix}"
        )
        if (
            not split_path.is_file()
            or g1.get("split_index_sha256", {}).get(split_name) != sha256_file(split_path)
        ):
            raise RuntimeError(
                f"G1 {split_name} split isolated index is missing or stale."
            )

    micro_batch = int(train_cfg.get("micro_batch_size", 32))
    effective_batch = int(train_cfg.get("effective_batch_size", 128))
    accumulation = max(1, int(np.ceil(effective_batch / micro_batch)))
    normal_cap = int(data_cfg.get("epoch_cap_n", 20000))
    model_names = ("bilstm", "transformer", "mamba", "hybrid")

    models_for_check = {
        name: build_model(name, config, num_classes=len(primary_classes)) for name in model_names
    }
    parameter_counts = {
        name: sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )
        for name, model in models_for_check.items()
    }
    del models_for_check

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "gate": "G4",
        "status": "measured_not_approved",
        "approved_tier": None,
        "timestamp": utc_timestamp(),
        "git_commit": commit,
        "config_sha256": config_hash,
        "config_path": str(args.config),
        "protocol": protocol,
        "primary_classes": list(primary_classes),
        "excluded_class_support_by_split": {
            split_name: {
                label: int(counts.get(split_name, 0))
                for label, counts in g1.get("excluded_class_support", {}).items()
            }
            for split_name in ("train", "validation")
        },
        "windows_seconds": windows,
        "seed": args.seed,
        "train_records": list(split.train_records),
        "validation_records": list(split.validation_records),
        "test_records_touched": False,
        "effective_batch_size": effective_batch,
        "micro_batch_size": micro_batch,
        "accumulation_steps": accumulation,
        "parameter_counts": parameter_counts,
        "g1_approval": str(gates_root / "G1_data_approval.json"),
        "g2_parameter_match": str(results_root / "metadata" / "parameter_match.json"),
        "g3_overfit": str(gates_root / "G3_single_batch_overfit.json"),
        "hardware": get_hardware_info(),
        "models": {},
        "window_measurements": {name: {} for name in model_names},
        "tier_estimate_note": (
            "Every model and requested ECG window is timed for one training epoch. "
            "Use the exact cells required by the chosen tier. Multiply measured full "
            "epoch times by the configured maximum epoch count for a conservative "
            "upper bound. This does not estimate the separately reported PTB-XL, "
            "probe, profiling, or figure generation workloads."
        ),
    }

    for window in windows:
        train_ds = MITBIHWindowDataset(
            index_path,
            processed_root / "signals",
            "train",
            window,
            int(data_cfg["sampling_rate"]),
            include_classes=primary_classes,
        )
        validation_ds = MITBIHWindowDataset(
            index_path,
            processed_root / "signals",
            "validation",
            window,
            int(data_cfg["sampling_rate"]),
            include_classes=primary_classes,
        )
        sampler = EpochCappedSampler(train_ds, normal_cap, seed=args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=micro_batch,
            sampler=sampler,
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        validation_loader = DataLoader(
            validation_ds,
            batch_size=micro_batch,
            shuffle=False,
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        class_weights = inverse_frequency_weights(
            train_ds.labels,
            len(primary_classes),
            float(train_cfg.get("class_weight_clip", 20.0)),
            normal_cap=normal_cap,
        )

        for name in model_names:
            set_seed(args.seed)
            model = build_model(name, config, num_classes=len(primary_classes))
            result = {
                "status": "not_measured",
                "parameters": parameter_counts[name],
                "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
                "attn_impl": getattr(model, "attn_impl", "not_applicable"),
                "window_seconds": window,
            }
            if (
                name in {"mamba", "hybrid"}
                and model.mamba_impl == "fallback"
                and not bool(config["model"].get("allow_slow_fallback_training", False))
            ):
                result.update({
                    "status": "unsupported",
                    "reason": (
                        "Official CUDA selective-scan kernel is required for this "
                        "registered full model timing."
                    ),
                })
                report["window_measurements"][name][str(window)] = result
                print(name, window, result)
                continue

            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            try:
                trainer = Trainer(
                    model,
                    learning_rate=float(train_cfg["learning_rate_grid"][1]),
                    weight_decay=float(train_cfg["weight_decay"]),
                    class_weights=class_weights,
                    gradient_clip=float(train_cfg["gradient_clip_norm"]),
                    accumulation_steps=accumulation,
                    warmup_fraction=float(train_cfg["warmup_fraction"]),
                    precision=str(train_cfg.get("mixed_precision", "auto")),
                )
                fit = trainer.fit(
                    train_loader,
                    validation_loader,
                    epochs=1,
                    patience=1,
                    checkpoint_path=None,
                )
                peak_allocated = (
                    float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                    if device.type == "cuda" else None
                )
                result.update({
                    "status": "completed",
                    "epoch_time_s": fit["mean_epoch_time_s"],
                    "train_epoch_time_s": fit["mean_train_epoch_time_s"],
                    "train_time_s": fit["train_time_s"],
                    "train_samples_per_epoch": fit["mean_samples_per_epoch"],
                    "train_throughput_sps": fit["mean_train_throughput_sps"],
                    "peak_allocated_mb": peak_allocated,
                    "precision_mode": fit["precision_mode"],
                    "validation_macro_f1": fit["best_val_macro_f1"],
                })
            except torch.cuda.OutOfMemoryError as exc:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                result.update({
                    "status": "oom",
                    "reason": str(exc).splitlines()[0][:500],
                    "peak_allocated_mb": (
                        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                        if device.type == "cuda" else None
                    ),
                })
            report["window_measurements"][name][str(window)] = result
            print(name, window, result)
            del model
            if "trainer" in locals():
                del trainer

    if 3.0 in windows:
        for name in model_names:
            report["models"][name] = report["window_measurements"][name].get(
                "3.0", report["window_measurements"][name].get("3")
            )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"G4 timing evidence saved to {target}")
    print("Review all model by window cells, then approve a tier explicitly.")


if __name__ == "__main__":
    main()
