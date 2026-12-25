"""Run one isolated supplemental CNN or RR control condition."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.evaluate import evaluate_classifier, save_predictions
from ecgstudy.models.supplemental import build_supplemental_model
from ecgstudy.supplemental import (
    SUPPLEMENTAL_LEDGER_COLUMNS,
    SUPPLEMENTAL_MODEL_NAMES,
    SUPPLEMENTAL_TIER_WINDOWS,
    build_supplemental_datasets,
    build_supplemental_loaders,
    load_supplemental_gates,
    load_supplemental_learning_rates,
    validate_rr_feature_artifacts,
)
from ecgstudy.train import Trainer
from ecgstudy.utils import (
    append_csv_row,
    get_git_commit,
    get_hardware_info,
    load_yaml,
    set_seed,
    sha256_file,
    utc_timestamp,
    write_json_atomic,
)


def _run_id(model_name: str, window: float, seed: int, protocol: str) -> str:
    return (
        f"supp_mitbih_{model_name}_{window:g}s_seed{int(seed)}_{protocol}"
    )


def _ledger_path(results_root: Path) -> Path:
    return results_root / "supplemental" / "runs.csv"


def _ensure_ledger_row(ledger_path: Path, row: dict) -> None:
    existing = set()
    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                existing.add(item.get("run_id", ""))
    if row["run_id"] not in existing:
        append_csv_row(ledger_path, row, SUPPLEMENTAL_LEDGER_COLUMNS)


def _load_completed_run(
    run_directory: Path,
    expected: dict,
    ledger_path: Path,
) -> dict | None:
    if not run_directory.exists():
        return None
    metadata_path = run_directory / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError(
            f"Partial supplemental run directory exists without metadata: {run_directory}. "
            "Do not overwrite it; inspect and quarantine the incomplete run."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise RuntimeError("Existing supplemental run is not marked complete.")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(
                f"Existing supplemental run has stale {key!r} provenance. "
                "Use a separate results directory for the new revision."
            )
    for key, filename in (
        ("checkpoint_sha256", "checkpoint.pt"),
        ("history_sha256", "history.csv"),
        ("predictions_sha256", "predictions.npz"),
    ):
        path = run_directory / filename
        if not path.is_file() or sha256_file(path) != metadata.get(key):
            raise RuntimeError(f"Existing supplemental run artifact {filename} is missing or corrupt.")
    row = metadata["ledger_row"]
    _ensure_ledger_row(ledger_path, row)
    print(f"Verified existing supplemental run {metadata['run_id']}, skipping retraining.")
    return {
        "run_id": metadata["run_id"],
        "status": "already_complete",
        "metrics": metadata["test_metrics"],
        "run_directory": str(run_directory),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", choices=SUPPLEMENTAL_MODEL_NAMES, required=True)
    parser.add_argument("--window", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--learning-rates",
        default="configs/supplemental_learning_rates.json",
    )
    args = parser.parse_args()

    if not math.isfinite(args.window) or args.window <= 0:
        raise ValueError("window must be a finite positive number.")
    config = load_yaml(args.config)
    data_cfg = config["data"]["mitbih"]
    if tuple(data_cfg["primary_classes"]) != ("N", "S", "V", "F"):
        raise ValueError("Supplemental runs require the registered four class task.")

    protocol = str(config.get("protocol", "strict_subject"))
    results_root = Path(config["paths"]["results"])
    processed_root = Path(config["paths"]["processed_data"])
    index_path = processed_root / f"mitbih_index_{protocol}.csv"
    validate_g1_data_approval(args.config, config, index_path)
    rr_artifacts = validate_rr_feature_artifacts(args.config, config, index_path)
    g5, g5_path, g5_sha256 = load_supplemental_gates(
        args.config, config, rr_artifacts, require_approved=True
    )
    learning_rates, learning_rates_sha256 = load_supplemental_learning_rates(
        args.learning_rates, args.config, rr_artifacts
    )
    if learning_rates.get("status") != "validation_selected" or learning_rates.get(
        "test_records_touched"
    ) is not False:
        raise RuntimeError("Supplemental learning rate file is not valid validation only G6 evidence.")
    if learning_rates.get("g5_report_sha256") != g5_sha256:
        raise RuntimeError("Supplemental learning rates were selected against a different G5 report.")

    tier = str(g5["approved_tier"])
    selected_windows = tuple(SUPPLEMENTAL_TIER_WINDOWS[tier])
    if args.model == "rr_only":
        if not math.isclose(float(args.window), 3.0):
            raise ValueError(
                "RR only has no waveform context length. Its registered reference run is 3 seconds only."
            )
    elif not any(math.isclose(float(args.window), value) for value in selected_windows):
        raise RuntimeError(
            f"Window {args.window:g}s is not included in the approved G5 tier {tier}."
        )
    if args.seed not in (range(5) if tier == "A" else range(3)):
        raise ValueError(f"Seed {args.seed} is not part of approved G5 tier {tier}.")

    selected_lr = float(learning_rates["models"][args.model]["learning_rate"])
    run_id = _run_id(args.model, args.window, args.seed, protocol)
    supplemental_root = results_root / "supplemental"
    final_directory = supplemental_root / "runs" / run_id
    ledger_path = _ledger_path(results_root)
    expected_provenance = {
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "config_sha256": sha256_file(args.config),
        "rr_feature_metadata_sha256": rr_artifacts["metadata_sha256"],
        "g5_report_sha256": g5_sha256,
        "learning_rates_sha256": learning_rates_sha256,
        "model": args.model,
        "window_seconds": float(args.window),
        "seed": int(args.seed),
        "learning_rate": selected_lr,
    }
    existing = _load_completed_run(
        final_directory, expected_provenance, ledger_path
    )
    if existing is not None:
        print(json.dumps(existing, indent=2, default=str))
        return

    datasets, input_provenance = build_supplemental_datasets(
        config, index_path, rr_artifacts, args.model, args.window,
        split_names=("train", "validation"),
    )
    loaders, class_weights, loader_info = build_supplemental_loaders(
        config, datasets, args.seed
    )
    set_seed(args.seed)
    model = build_supplemental_model(
        args.model, config, num_classes=len(data_cfg["primary_classes"])
    )
    parameters = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )
    training_cfg = config["training"]
    hardware = get_hardware_info()
    trainer = Trainer(
        model,
        learning_rate=selected_lr,
        weight_decay=float(training_cfg["weight_decay"]),
        class_weights=class_weights,
        gradient_clip=float(training_cfg["gradient_clip_norm"]),
        accumulation_steps=loader_info["accumulation_steps"],
        warmup_fraction=float(training_cfg["warmup_fraction"]),
        precision=str(training_cfg.get("mixed_precision", "auto")),
    )

    supplemental_root.mkdir(parents=True, exist_ok=True)
    staging_root = supplemental_root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_directory = Path(tempfile.mkdtemp(prefix=f"{run_id}.", dir=staging_root))
    try:
        checkpoint_path = stage_directory / "checkpoint.pt"
        trained = trainer.fit(
            loaders["train"],
            loaders["validation"],
            epochs=int(training_cfg["max_epochs"]),
            patience=int(training_cfg["early_stopping_patience"]),
            checkpoint_path=checkpoint_path,
        )
        pd.DataFrame(trained["history"]).to_csv(
            stage_directory / "history.csv", index=False
        )

        # Test data is constructed only after validation has selected the checkpoint.
        test_datasets, test_input_provenance = build_supplemental_datasets(
            config, index_path, rr_artifacts, args.model, args.window,
            split_names=("test",),
        )
        test_dataset = test_datasets["test"]
        test_loader = DataLoader(
            test_dataset,
            batch_size=loader_info["batch_size"],
            shuffle=False,
            num_workers=int(training_cfg.get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
        )
        metrics, outputs = evaluate_classifier(
            model,
            test_loader,
            trainer.device,
            require_beat_identity=True,
        )
        if outputs["y_true"].size != len(test_dataset):
            raise RuntimeError("Supplemental test predictions do not cover every test beat.")
        save_predictions(stage_directory / "predictions.npz", outputs)

        class_support = {
            class_name: int(np.sum(outputs["y_true"] == class_id))
            for class_id, class_name in enumerate(test_dataset.class_names)
        }
        f1 = metrics["f1"]
        row = {
            "run_id": run_id,
            "timestamp": utc_timestamp(),
            "git_commit": get_git_commit(),
            "config_sha256": expected_provenance["config_sha256"],
            "rr_feature_metadata_sha256": rr_artifacts["metadata_sha256"],
            "protocol": protocol,
            "dataset": "MIT-BIH",
            "task": "supplemental four class N, S, V, F beat classification",
            "model": args.model,
            "window_s": float(args.window),
            "seed": int(args.seed),
            "learning_rate": selected_lr,
            "params": int(parameters),
            "epochs_run": int(trained["epochs_run"]),
            "best_epoch": int(trained["best_epoch"]),
            "val_macro_f1": float(trained["best_val_macro_f1"]),
            "test_macro_f1_4": float(metrics["macro_f1_4"]),
            "f1_N": float(f1["N"]),
            "f1_S": float(f1["S"]),
            "f1_V": float(f1["V"]),
            "f1_F": float(f1["F"]),
            "support_N": class_support["N"],
            "support_S": class_support["S"],
            "support_V": class_support["V"],
            "support_F": class_support["F"],
            "train_time_s": float(trained["train_time_s"]),
            "epoch_time_s": float(trained["mean_epoch_time_s"]),
            "train_throughput_sps": float(trained["mean_train_throughput_sps"]),
            "gpu": hardware["gpu"],
            "precision_mode": trained["precision_mode"],
            "test_examples": int(len(test_dataset)),
            "run_directory": str(final_directory),
        }
        metadata = {
            **expected_provenance,
            "status": "complete",
            "created_at_utc": utc_timestamp(),
            "protocol": protocol,
            "primary_classes": list(test_dataset.class_names),
            "train_examples": int(len(datasets["train"])),
            "validation_examples": int(len(datasets["validation"])),
            "test_examples": int(len(test_dataset)),
            "test_records": sorted(set(int(value) for value in outputs["records"])),
            "test_subjects": sorted(set(str(value) for value in outputs["subject_groups"])),
            "test_class_support": class_support,
            "test_metrics": metrics,
            "training": trained,
            "hardware": hardware,
            "model_capacity": {
                "model_name": model.model_name,
                "trainable_parameters": int(parameters),
            },
            "input_provenance": {
                **input_provenance,
                "test": test_input_provenance,
            },
            "rr_feature_semantics": {
                "uses_rr_features": bool(input_provenance["uses_rr"]),
                "uses_waveform": bool(input_provenance["uses_waveform"]),
                "uses_following_rr": True,
                "causal": False,
                "deployment_status": "oracle, offline, annotation assisted",
            } if input_provenance["uses_rr"] else {
                "uses_rr_features": False,
                "uses_waveform": True,
            },
            "g1_approval_sha256": sha256_file(
                results_root / "gates" / "G1_data_approval.json"
            ),
            "g5_report_sha256": g5_sha256,
            "learning_rates_sha256": learning_rates_sha256,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "history_sha256": sha256_file(stage_directory / "history.csv"),
            "predictions_sha256": sha256_file(stage_directory / "predictions.npz"),
            "ledger_row": row,
        }
        write_json_atomic(stage_directory / "metadata.json", metadata)

        final_directory.parent.mkdir(parents=True, exist_ok=True)
        if final_directory.exists():
            raise FileExistsError(
                f"Supplemental run directory appeared during training: {final_directory}"
            )
        os.replace(stage_directory, final_directory)
        _ensure_ledger_row(ledger_path, row)
        print(json.dumps({
            "run_id": run_id,
            "status": "complete",
            "metrics": metrics,
            "checkpoint": str(final_directory / "checkpoint.pt"),
            "predictions": str(final_directory / "predictions.npz"),
            "metadata": str(final_directory / "metadata.json"),
        }, indent=2, default=str))
    except Exception:
        shutil.rmtree(stage_directory, ignore_errors=True)
        raise


def _ensure_ledger_row(ledger_path: Path, row: dict) -> None:
    existing = set()
    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                existing.add(item.get("run_id", ""))
    if row["run_id"] not in existing:
        from ecgstudy.utils import append_csv_row
        append_csv_row(ledger_path, row, SUPPLEMENTAL_LEDGER_COLUMNS)


if __name__ == "__main__":
    main()
