"""Select one learning rate per model using only the fixed 3 s validation split."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import math
from torch.utils.data import DataLoader
from ecgstudy.data.datasets import EpochCappedSampler, MITBIHWindowDataset
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.experiment import (
    REGISTERED_MODEL_FAMILIES,
    validate_g1_data_approval,
    validate_training_gate_approvals,
)
from ecgstudy.models.factory import build_model
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    get_git_commit, get_hardware_info, load_yaml, set_seed, utc_timestamp, sha256_file,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--models", nargs="+", default=["bilstm", "transformer", "mamba", "hybrid"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", default="configs/learning_rates.json")
    args = parser.parse_args()
    config = load_yaml(args.config)
    data = config["data"]["mitbih"]
    primary_classes = tuple(data["primary_classes"])
    if primary_classes != ("N", "S", "V", "F"):
        raise ValueError("Learning rate selection requires the registered N/S/V/F task.")
    if tuple(args.models) != REGISTERED_MODEL_FAMILIES:
        raise ValueError(
            "Learning rate selection must evaluate all four registered model families "
            "in the registered order."
        )
    train_cfg = config["training"]
    max_epochs = int(train_cfg["max_epochs"])
    epochs = max_epochs if args.epochs is None else int(args.epochs)
    if epochs != max_epochs:
        raise ValueError(
            "Registered learning rate selection must use the configured maximum epoch budget."
        )
    if epochs < 1:
        raise ValueError("Learning rate selection epochs must be positive.")
    split = resolve_mitbih_splits(
        config.get("protocol", "strict_subject"),
        load_validation_records(data["validation_records_file"]),
    )
    index_path = Path(config["paths"]["processed_data"]) / f"mitbih_index_{split.protocol}.csv"
    signal_dir = Path(config["paths"]["processed_data"]) / "signals"
    validate_g1_data_approval(args.config, config, index_path)
    validate_training_gate_approvals(
        args.config, config,
        float(train_cfg.get("learning_rate_selection_window_seconds", 3.0)),
        purpose="learning_rate_selection",
    )
    train_ds = MITBIHWindowDataset(
        index_path, signal_dir, "train", 3.0, data["sampling_rate"],
        include_classes=primary_classes,
    )
    val_ds = MITBIHWindowDataset(
        index_path, signal_dir, "validation", 3.0, data["sampling_rate"],
        include_classes=primary_classes,
    )
    train_cfg = config["training"]
    batch = int(train_cfg.get("micro_batch_size", 32))
    selection_seed = int(train_cfg.get("learning_rate_selection_seed", 0))
    train_loader = DataLoader(
        train_ds, batch_size=batch,
        sampler=EpochCappedSampler(
            train_ds, int(data["epoch_cap_n"]), seed=selection_seed
        ),
    )
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False)
    weights = inverse_frequency_weights(
        train_ds.labels, len(primary_classes),
        float(train_cfg["class_weight_clip"]),
        normal_cap=int(data["epoch_cap_n"]),
    )
    learning_rate_grid = [float(value) for value in train_cfg["learning_rate_grid"]]
    if (
        len(learning_rate_grid) < 2
        or len(learning_rate_grid) != len(set(learning_rate_grid))
        or any(not math.isfinite(value) or value <= 0 for value in learning_rate_grid)
    ):
        raise ValueError(
            "The registered learning rate grid must contain unique positive finite values."
        )
    output = {
        "selected_at_utc": utc_timestamp(), "git_commit": get_git_commit(),
        "protocol": split.protocol, "validation_records": list(split.validation_records),
        "config_path": str(args.config), "config_sha256": sha256_file(args.config),
        "window_seconds": float(train_cfg.get("learning_rate_selection_window_seconds", 3.0)),
        "seed": selection_seed, "epochs_requested": epochs,
        "primary_classes": list(primary_classes),
        "learning_rate_grid": learning_rate_grid,
        "models": {}, "hardware": get_hardware_info(),
        "selection_rule": "highest validation macro F1 over N,S,V,F; ties prefer lower LR",
    }
    for model_name in args.models:
        best = None
        trials = []
        for learning_rate in train_cfg["learning_rate_grid"]:
            set_seed(selection_seed)
            model = build_model(
                model_name, config, num_classes=len(primary_classes)
            )
            if (
                model_name in {"mamba", "hybrid"}
                and model.mamba_impl == "fallback"
                and not bool(config["model"].get("allow_slow_fallback_training", False))
            ):
                raise RuntimeError(
                    "Learning-rate selection for Mamba and hybrid requires the official CUDA "
                    "selective-scan kernel. Install mamba-ssm or explicitly enable the slow fallback."
                )
            trainer = Trainer(
                model, learning_rate=float(learning_rate),
                weight_decay=float(train_cfg["weight_decay"]), class_weights=weights,
                gradient_clip=float(train_cfg["gradient_clip_norm"]),
                accumulation_steps=max(
                    1, math.ceil(int(train_cfg["effective_batch_size"]) / batch)
                ),
                warmup_fraction=float(train_cfg["warmup_fraction"]),
                precision=str(train_cfg.get("mixed_precision", "auto")),
            )
            fit = trainer.fit(
                train_loader, val_loader, epochs=epochs,
                patience=int(train_cfg["early_stopping_patience"]),
            )
            trial = {
                "learning_rate": float(learning_rate),
                "best_validation_macro_f1": float(fit["best_val_macro_f1"]),
                "best_epoch": int(fit["best_epoch"]),
                "epochs_run": int(fit["epochs_run"]),
                "precision_mode": fit["precision_mode"],
            }
            trials.append(trial)
            if best is None or trial["best_validation_macro_f1"] > best["best_validation_macro_f1"]:
                best = trial
            elif trial["best_validation_macro_f1"] == best["best_validation_macro_f1"] and trial["learning_rate"] < best["learning_rate"]:
                best = trial
            print(model_name, trial)
        best["trials"] = trials
        output["models"][model_name.lower().replace("-", "_")] = best
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved validation-selected learning rates to {target}")

if __name__ == "__main__":
    main()
