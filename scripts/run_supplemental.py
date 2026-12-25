"""Run one strict-subject supplemental CNN or RR condition."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ecgstudy.evaluate import evaluate_classifier, save_predictions
from ecgstudy.supplemental import (
    SUPPLEMENTAL_LEDGER_COLUMNS,
    build_supplemental_dataset,
    build_supplemental_loader,
    build_supplemental_model_for_context,
    load_supplemental_context,
    read_supplemental_gate,
    read_supplemental_g4_approval,
    supplemental_context_keys,
    supplemental_reference_window,
    supplemental_root,
    validate_supplemental_learning_rate_payload,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    append_csv_row,
    get_hardware_info,
    set_seed,
    sha256_file,
    utc_timestamp,
    write_json_atomic,
)


def _condition_label(context, model_name: str, window: float) -> str:
    if model_name in context["context_independent_models"]:
        if not np.isclose(
            float(window),
            float(context["context_independent_reference_window_seconds"]),
        ):
            raise ValueError("Context independent RR only run must use its registered 3 second loader reference.")
        return "context_independent"
    key = format(float(window), "g")
    if key not in supplemental_context_keys(context, model_name):
        raise ValueError(f"Window {window:g}s is not registered for {model_name}.")
    return key


def _run_id(model_name: str, condition_label: str, seed: int, protocol: str) -> str:
    return f"supplemental_{model_name}_{condition_label}_seed{int(seed)}_{protocol}"


def _ensure_ledger_row(path: Path, row: dict) -> None:
    """Append a missing row or verify the unique existing row matches metadata exactly."""
    matching_rows = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != SUPPLEMENTAL_LEDGER_COLUMNS:
                raise RuntimeError(
                    f"Supplemental ledger schema mismatch in {path}: "
                    f"{reader.fieldnames!r}."
                )
            matching_rows = [
                item for item in reader
                if item.get("run_id", "") == str(row.get("run_id", ""))
            ]

    if len(matching_rows) > 1:
        raise RuntimeError(
            f"Supplemental ledger contains {len(matching_rows)} rows for run "
            f"{row.get('run_id')!r}; manual reconciliation is required."
        )
    if matching_rows:
        existing = matching_rows[0]
        mismatches = []
        for key in SUPPLEMENTAL_LEDGER_COLUMNS:
            expected_value = row.get(key, "")
            expected_text = "" if expected_value is None else str(expected_value)
            if existing.get(key, "") != expected_text:
                mismatches.append(key)
        if mismatches:
            raise RuntimeError(
                f"Supplemental ledger row for {row.get('run_id')!r} disagrees with "
                f"completed run metadata in fields: {mismatches}."
            )
        return

    append_csv_row(path, row, SUPPLEMENTAL_LEDGER_COLUMNS)


def _verify_completed_run(run_directory: Path, expected: dict, ledger_path: Path) -> dict | None:
    if not run_directory.exists():
        return None
    metadata_path = run_directory / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError(
            f"Partial run exists without metadata: {run_directory}. "
            "Do not overwrite it. Inspect and quarantine it first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise RuntimeError(f"Existing supplemental run {metadata.get('run_id')} is not complete.")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(
                f"Existing run has stale {key!r} provenance. Use a new results directory "
                "for this source or protocol revision."
            )
    for key, filename in (
        ("checkpoint_sha256", "checkpoint.pt"),
        ("history_sha256", "history.csv"),
        ("predictions_sha256", "predictions.npz"),
    ):
        artifact = run_directory / filename
        if not artifact.is_file() or sha256_file(artifact) != metadata.get(key):
            raise RuntimeError(f"Existing supplemental artifact {filename} is missing or corrupt.")
    _ensure_ledger_row(ledger_path, metadata["ledger_row"])
    print(f"Verified completed run {metadata['run_id']}; skipping retraining.")
    return {"run_id": metadata["run_id"], "status": "already_complete"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    parser.add_argument("--model", required=True, choices=(
        "multiscale_cnn", "multiscale_cnn_rr", "rr_only"
    ))
    parser.add_argument("--window", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    if args.model not in context["models"] or args.seed not in context["seeds"]:
        raise ValueError("Requested model or seed is not in the supplemental configuration.")
    label = _condition_label(context, args.model, args.window)
    read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    g4 = read_supplemental_g4_approval(context)
    g5 = read_supplemental_gate(
        context, "G5_learning_rates", expected_status="validation_selected"
    )
    selected_lrs = validate_supplemental_learning_rate_payload(context, g5)
    if g5.get("test_records_touched") is not False:
        raise RuntimeError("G5 learning rate selection must not inspect test data.")

    selected_lr = float(selected_lrs[args.model])
    protocol = context["protocol"]
    base = context["base_config"]
    training = base["training"]
    results_root = Path(base["paths"]["results"])
    root = supplemental_root(base)
    run_label = (
        "context_independent"
        if args.model in context["context_independent_models"]
        else f"{args.window:g}s"
    )
    run_id = _run_id(args.model, run_label, args.seed, protocol)
    final_dir = root / "runs" / run_id
    ledger_path = root / "runs.csv"
    expected = {
        "run_id": run_id,
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "rr_feature_metadata_sha256": context["rr_feature_metadata_sha256"],
        "g1_approval_sha256": context["g1_approval_sha256"],
        "g2_capacity_sha256": sha256_file(
            root / "gates" / "G2_capacity.json"
        ),
        "g3_overfit_sha256": sha256_file(
            root / "gates" / "G3_overfit.json"
        ),
        "g4_approval_sha256": sha256_file(
            root / "gates" / "G4_approval.json"
        ),
        "g5_learning_rates_sha256": sha256_file(
            root / "gates" / "G5_learning_rates.json"
        ),
        "model": args.model,
        "context_key": label,
        "window_seconds": float(args.window),
        "seed": int(args.seed),
        "learning_rate": selected_lr,
    }
    completed = _verify_completed_run(final_dir, expected, ledger_path)
    if completed is not None:
        print(json.dumps(completed, indent=2))
        return

    train_ds = build_supplemental_dataset(context, args.model, "train", args.window)
    validation_ds = build_supplemental_dataset(context, args.model, "validation", args.window)
    train_loader = build_supplemental_loader(
        train_ds, base, shuffle=True, seed=args.seed
    )
    validation_loader = build_supplemental_loader(
        validation_ds, base, shuffle=False, seed=args.seed
    )
    set_seed(args.seed)
    model = build_supplemental_model_for_context(context, args.model)
    parameters = int(sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    ))
    class_weights = inverse_frequency_weights(
        train_ds.labels,
        len(context["primary_classes"]),
        float(training.get("class_weight_clip", 20.0)),
        normal_cap=int(base["data"]["mitbih"].get("epoch_cap_n", 20000)),
    )
    trainer = Trainer(
        model,
        learning_rate=selected_lr,
        weight_decay=float(training["weight_decay"]),
        class_weights=class_weights,
        gradient_clip=float(training["gradient_clip_norm"]),
        accumulation_steps=max(
            1,
            int(
                (int(training.get("effective_batch_size", 128))
                 + int(training.get("micro_batch_size", 32)) - 1)
                // int(training.get("micro_batch_size", 32))
            ),
        ),
        warmup_fraction=float(training["warmup_fraction"]),
        precision=str(training.get("mixed_precision", "auto")),
    )

    root.mkdir(parents=True, exist_ok=True)
    staging_root = root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f"{run_id}.", dir=staging_root))
    try:
        checkpoint_path = stage_dir / "checkpoint.pt"
        trained = trainer.fit(
            train_loader,
            validation_loader,
            epochs=int(training["max_epochs"]),
            patience=int(training["early_stopping_patience"]),
            checkpoint_path=checkpoint_path,
        )
        pd.DataFrame(trained["history"]).to_csv(stage_dir / "history.csv", index=False)

        # The test split is opened only after Trainer.fit has selected and restored
        # the best checkpoint using the fixed validation split.
        test_ds = build_supplemental_dataset(
            context, args.model, "test", args.window
        )
        test_loader = build_supplemental_loader(
            test_ds, base, shuffle=False, seed=args.seed
        )
        metrics, outputs = evaluate_classifier(
            model, test_loader, trainer.device, require_beat_identity=True
        )
        if outputs["y_true"].size != len(test_ds):
            raise RuntimeError("Test prediction count does not cover the entire test dataset.")
        save_predictions(stage_dir / "predictions.npz", outputs)

        class_support = {
            name: int(np.sum(outputs["y_true"] == class_id))
            for class_id, name in enumerate(test_ds.class_names)
        }
        f1 = metrics["f1"]
        hardware = get_hardware_info()
        row = {
            "run_id": run_id,
            "timestamp": utc_timestamp(),
            "git_commit": context["git_commit"],
            "config_sha256": context["base_config_sha256"],
            "rr_feature_metadata_sha256": context["rr_feature_metadata_sha256"],
            "protocol": protocol,
            "dataset": "MIT-BIH",
            "task": "supplemental N, S, V, F beat classification",
            "model": args.model,
            "window_s": float(args.window),
            "seed": int(args.seed),
            "learning_rate": selected_lr,
            "params": parameters,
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
            "gpu": hardware.get("gpu", "unknown"),
            "precision_mode": trained["precision_mode"],
            "test_examples": int(len(test_ds)),
            "run_directory": str(final_dir),
        }
        metadata = {
            **expected,
            "status": "complete",
            "timestamp": utc_timestamp(),
            "protocol": protocol,
            "primary_classes": list(test_ds.class_names),
            "train_examples": int(len(train_ds)),
            "validation_examples": int(len(validation_ds)),
            "test_examples": int(len(test_ds)),
            "test_records": sorted(set(int(value) for value in outputs["records"])),
            "test_subjects": sorted(set(str(value) for value in outputs["subject_groups"])),
            "test_class_support": class_support,
            "test_metrics": metrics,
            "training": trained,
            "hardware": hardware,
            "model_capacity": {
                "model_name": str(model.model_name),
                "trainable_parameters": parameters,
                "parameter_matching_claim": False,
            },
            "input_mode": {
                "waveform_loaded": args.model != "rr_only",
                "uses_waveform": args.model != "rr_only",
                "uses_rr_features": args.model != "multiscale_cnn",
                "rr_semantics": (
                    "future annotation timing, oracle, offline and non causal"
                    if args.model != "multiscale_cnn"
                    else "not used"
                ),
            },
            "g2_capacity_sha256": expected["g2_capacity_sha256"],
            "g3_overfit_sha256": expected["g3_overfit_sha256"],
            "g4_approval_sha256": expected["g4_approval_sha256"],
            "g5_learning_rates_sha256": expected["g5_learning_rates_sha256"],
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "history_sha256": sha256_file(stage_dir / "history.csv"),
            "predictions_sha256": sha256_file(stage_dir / "predictions.npz"),
            "ledger_row": row,
        }
        write_json_atomic(stage_dir / "metadata.json", metadata)
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            raise FileExistsError(f"Run directory appeared during training: {final_dir}")
        os.replace(stage_dir, final_dir)
        checkpoint_root = root / "checkpoints"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        profile_checkpoint = checkpoint_root / (
            f"supplemental_{args.model}_{run_label}_seed{args.seed}_{protocol}.pt"
        )
        checkpoint_tmp = profile_checkpoint.with_suffix(".pt.tmp")
        shutil.copy2(final_dir / "checkpoint.pt", checkpoint_tmp)
        checkpoint_tmp.replace(profile_checkpoint)
        _ensure_ledger_row(ledger_path, row)
        print(json.dumps({
            "run_id": run_id,
            "status": "complete",
            "context_behavior": (
                "context_invariant"
                if args.model in context["context_independent_models"]
                else "context_dependent"
            ),
            "test_metrics": metrics,
            "run_directory": str(final_dir),
            "test_records_touched_after_validation_checkpoint": True,
        }, indent=2, default=str))
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
