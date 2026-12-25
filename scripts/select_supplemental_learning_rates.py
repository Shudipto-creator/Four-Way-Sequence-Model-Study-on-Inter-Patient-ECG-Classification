"""Select separate supplemental learning rates using only the fixed validation split."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.models.supplemental import build_supplemental_model
from ecgstudy.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    build_supplemental_datasets,
    build_supplemental_loaders,
    load_supplemental_gates,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--output",
        default="configs/supplemental_learning_rates.json",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    data_cfg = config["data"]["mitbih"]
    primary_classes = tuple(data_cfg["primary_classes"])
    if primary_classes != ("N", "S", "V", "F"):
        raise ValueError("Supplemental learning rate selection requires the N, S, V, F task.")
    training_cfg = config["training"]
    maximum_epochs = int(training_cfg["max_epochs"])
    epochs = maximum_epochs if args.epochs is None else int(args.epochs)
    if epochs != maximum_epochs:
        raise ValueError(
            "Supplemental learning rate selection must use the configured maximum epoch budget."
        )
    if epochs < 1:
        raise ValueError("The learning rate selection epoch budget must be positive.")

    grid = [float(value) for value in training_cfg["learning_rate_grid"]]
    if (
        len(grid) < 2
        or len(grid) != len(set(grid))
        or any(not math.isfinite(value) or value <= 0 for value in grid)
    ):
        raise ValueError("The learning rate grid must contain unique positive finite values.")

    protocol = str(config.get("protocol", "strict_subject"))
    processed_root = Path(config["paths"]["processed_data"])
    index_path = processed_root / f"mitbih_index_{protocol}.csv"
    validate_g1_data_approval(args.config, config, index_path)
    rr_artifacts = validate_rr_feature_artifacts(args.config, config, index_path)
    g5, g5_path, g5_sha256 = load_supplemental_gates(
        args.config, config, rr_artifacts, require_approved=True
    )
    if g5["models"].keys() != set(SUPPLEMENTAL_MODEL_NAMES):
        raise RuntimeError("G5 does not contain the required three learning rate reference timings.")

    selection_seed = int(training_cfg.get("supplemental_learning_rate_selection_seed", 0))
    output = {
        "gate": "G6",
        "status": "validation_selected",
        "selected_at_utc": utc_timestamp(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "config_sha256": sha256_file(args.config),
        "protocol": protocol,
        "primary_classes": list(primary_classes),
        "window_seconds": 3.0,
        "seed": selection_seed,
        "epochs_requested": epochs,
        "learning_rate_grid": grid,
        "g5_report": str(g5_path),
        "g5_report_sha256": g5_sha256,
        "rr_feature_metadata_sha256": rr_artifacts["metadata_sha256"],
        "hardware": get_hardware_info(),
        "selection_rule": (
            "Highest validation macro F1 over N, S, V, F; exact ties prefer lower learning rate."
        ),
        "test_records_touched": False,
        "models": {},
    }

    for model_name in SUPPLEMENTAL_MODEL_NAMES:
        datasets, _input_metadata = build_supplemental_datasets(
            config, index_path, rr_artifacts, model_name, 3.0,
            split_names=("train", "validation"),
        )
        loaders, class_weights, loader_info = build_supplemental_loaders(
            config, datasets, selection_seed
        )
        best = None
        trials = []
        for learning_rate in grid:
            set_seed(selection_seed)
            model = build_supplemental_model(
                model_name, config, num_classes=len(primary_classes)
            )
            trainer = Trainer(
                model,
                learning_rate=learning_rate,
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
                epochs=epochs,
                patience=int(training_cfg["early_stopping_patience"]),
                checkpoint_path=None,
            )
            trial = {
                "learning_rate": learning_rate,
                "best_validation_macro_f1": float(fitted["best_val_macro_f1"]),
                "best_epoch": int(fitted["best_epoch"]),
                "epochs_run": int(fitted["epochs_run"]),
                "precision_mode": fitted["precision_mode"],
                "mean_epoch_time_s": float(fitted["mean_epoch_time_s"]),
            }
            trials.append(trial)
            if (
                best is None
                or trial["best_validation_macro_f1"] > best["best_validation_macro_f1"]
                or (
                    trial["best_validation_macro_f1"] == best["best_validation_macro_f1"]
                    and trial["learning_rate"] < best["learning_rate"]
                )
            ):
                best = trial
            print(model_name, trial)

        best = dict(best)
        best["trials"] = trials
        best["loader"] = loader_info
        output["models"][model_name] = best

    if set(output["models"]) != set(SUPPLEMENTAL_MODEL_NAMES):
        raise RuntimeError("Supplemental learning rate selection did not cover all three controls.")
    write_json_atomic(args.output, output)
    print(json.dumps({
        "status": output["status"],
        "models": {
            name: item["learning_rate"] for name, item in output["models"].items()
        },
        "test_records_touched": output["test_records_touched"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
