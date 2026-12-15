"""Measure one training epoch per model for the G4 compute-budget gate."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecgstudy.data.datasets import EpochCappedSampler, MITBIHWindowDataset
from ecgstudy.data.labels import AAMI_CLASSES
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.models.factory import assert_parameter_match, build_model
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    get_git_commit, get_hardware_info, load_yaml, set_seed, sha256_file, utc_timestamp,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", default="results/gates/G4_compute_budget.json")
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = load_yaml(args.config)
    data_cfg = config["data"]["mitbih"]
    train_cfg = config["training"]
    protocol = config.get("protocol", "strict_subject")
    split = resolve_mitbih_splits(
        protocol, load_validation_records(data_cfg["validation_records_file"])
    )
    root = Path(config["paths"]["processed_data"])
    index = root / f"mitbih_index_{protocol}.csv"
    signals = root / "signals"
    train_ds = MITBIHWindowDataset(
        index, signals, "train", args.window, int(data_cfg["sampling_rate"])
    )
    validation_ds = MITBIHWindowDataset(
        index, signals, "validation", args.window, int(data_cfg["sampling_rate"])
    )

    micro_batch = int(train_cfg.get("micro_batch_size", 32))
    effective_batch = int(train_cfg.get("effective_batch_size", 128))
    accumulation = max(1, int(np.ceil(effective_batch / micro_batch)))
    normal_cap = int(data_cfg.get("epoch_cap_n", 20000))
    sampler = EpochCappedSampler(train_ds, normal_cap, seed=args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=micro_batch, sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_ds, batch_size=micro_batch, shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    class_weights = inverse_frequency_weights(
        train_ds.labels, len(AAMI_CLASSES),
        float(train_cfg.get("class_weight_clip", 20.0)),
        normal_cap=normal_cap,
    )

    set_seed(args.seed)
    model_names = ("bilstm", "transformer", "mamba", "hybrid")
    models_for_check = {name: build_model(name, config) for name in model_names}
    parameter_tolerance = float(config["model"]["parameter_match_tolerance"])
    parameter_report = assert_parameter_match(
        models_for_check,
        tolerance=parameter_tolerance,
        hard_limit=float(config["model"]["parameter_match_hard_limit"]),
    )
    del models_for_check
    if float(parameter_report["relative_spread"]) > parameter_tolerance:
        raise RuntimeError("The measured full-model parameter spread exceeds the target tolerance.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "gate": "G4",
        "status": "measured_not_approved",
        "approved_tier": None,
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "config_sha256": sha256_file(args.config),
        "protocol": protocol,
        "window_seconds": args.window,
        "seed": args.seed,
        "train_records": list(split.train_records),
        "validation_records": list(split.validation_records),
        "test_records_touched": False,
        "effective_batch_size": effective_batch,
        "micro_batch_size": micro_batch,
        "accumulation_steps": accumulation,
        "parameter_match": parameter_report,
        "hardware": get_hardware_info(),
        "models": {},
        "tier_estimate_note": (
            "These are measured one-epoch timings at the registered 3-second condition. "
            "Use them to estimate the selected experiment matrix, then record the estimate "
            "and approve one tier explicitly. Do not treat this one-epoch sample as a full-run ETA."
        ),
    }

    for name in model_names:
        set_seed(args.seed)
        model = build_model(name, config)
        if (
            name in {"mamba", "hybrid"}
            and model.mamba_impl == "fallback"
            and not bool(config["model"].get("allow_slow_fallback_training", False))
        ):
            raise RuntimeError(
                f"{name} resolved to the pure-PyTorch fallback. Install the official "
                "CUDA Mamba kernel before measuring the registered full benchmark."
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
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
            train_loader, validation_loader, epochs=1, patience=1,
            checkpoint_path=None,
        )
        peak_allocated = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            if device.type == "cuda" else None
        )
        report["models"][name] = {
            "parameters": parameter_report["counts"][name],
            "epoch_time_s": fit["mean_epoch_time_s"],
            "train_epoch_time_s": fit["mean_train_epoch_time_s"],
            "train_time_s": fit["train_time_s"],
            "train_samples_per_epoch": fit["mean_samples_per_epoch"],
            "train_throughput_sps": fit["mean_train_throughput_sps"],
            "peak_allocated_mb": peak_allocated,
            "precision_mode": fit["precision_mode"],
            "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
            "attn_impl": getattr(model, "attn_impl", "not_applicable"),
            "validation_macro_f1": fit["best_val_macro_f1"],
        }
        print(name, report["models"][name])

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    import json
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"G4 timing evidence saved to {target}")
    print("Review the measured cost, document the estimate, then approve a tier explicitly.")


if __name__ == "__main__":
    main()
