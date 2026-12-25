"""Run the separate, gated three model supplemental benchmark matrix."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.evaluate import evaluate_classifier, save_predictions
from ecgstudy.supplemental import (
    build_supplemental_dataset,
    build_supplemental_loader,
    build_supplemental_model_for_context,
    load_supplemental_context,
    read_supplemental_gate,
    supplemental_root,
    validate_supplemental_learning_rate_payload,
    supplemental_context_keys,
    supplemental_reference_window,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    append_csv_row,
    get_hardware_info,
    set_seed,
    utc_timestamp,
    write_json_atomic,
)


SUPPLEMENTAL_RUN_COLUMNS = [
    "run_id", "timestamp", "git_commit", "protocol", "dataset", "task",
    "model", "model_display_name", "architecture", "window_s", "context_behavior",
    "sampling_rate_hz", "length_samples",
    "tokens", "patch", "seed", "lr", "effective_batch", "params",
    "epochs_run", "best_epoch", "val_macro_f1", "test_macro_f1_4",
    "f1_N", "f1_S", "f1_V", "f1_F",
    "prec_N", "prec_S", "prec_V", "prec_F",
    "rec_N", "rec_S", "rec_V", "rec_F",
    "support_N", "support_S", "support_V", "support_F",
    "train_time_s", "epoch_time_s", "train_epoch_time_s",
    "train_samples_per_epoch", "train_throughput_sps",
    "gpu", "precision_mode", "uses_waveform", "uses_rr_features",
    "rr_deployment_status", "rr_feature_metadata_sha256",
    "base_config_sha256", "supplemental_config_sha256",
]


def _artifact_paths(root: Path, run_id: str) -> dict[str, Path]:
    return {
        "checkpoint": root / "checkpoints" / f"{run_id}.pt",
        "history": root / "history" / f"{run_id}.csv",
        "metadata": root / "metadata" / f"{run_id}.json",
        "predictions": root / "preds" / f"{run_id}.npz",
    }


def _assert_new_run(paths: dict[str, Path], ledger: Path, run_id: str) -> None:
    existing = [str(path) for path in paths.values() if path.exists()]
    if ledger.is_file():
        with ledger.open("r", encoding="utf-8", newline="") as handle:
            rows = [
                row for row in csv.DictReader(handle)
                if row.get("run_id") == run_id
            ]
        if rows:
            existing.append(f"{ledger} row for {run_id}")
    if existing:
        raise RuntimeError(
            f"Supplemental run {run_id} already has artifacts: {existing}. "
            "Inspect and verify the prior run before resuming; this runner never overwrites."
        )


def _rr_file_sha(context: dict, split: str, model_name: str) -> str:
    if model_name == "multiscale_cnn":
        return ""
    item = context["rr_metadata"]["split_artifacts"][split]
    return str(item["sha256"])


def _metadata_digest(context: dict) -> str:
    from ecgstudy.supplemental import supplemental_metadata_digest
    return supplemental_metadata_digest(context)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--windows", nargs="+", type=float, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity")
    read_supplemental_gate(context, "G3_overfit")
    read_supplemental_gate(
        context, "G4_approval",
        expected_status="approved_after_measured_budget_review",
    )

    lr_path = supplemental_root(context["base_config"]) / "learning_rates.json"
    if not lr_path.is_file():
        raise FileNotFoundError("Validation selected supplemental learning rates are missing.")
    lr_payload = json.loads(lr_path.read_text(encoding="utf-8"))
    selected_lrs = validate_supplemental_learning_rate_payload(context, lr_payload)

    models = tuple(args.models) if args.models is not None else context["models"]
    windows = tuple(float(v) for v in args.windows) if args.windows is not None else context["windows_seconds"]
    seeds = tuple(int(v) for v in args.seeds) if args.seeds is not None else context["seeds"]
    if models != context["models"] or windows != context["windows_seconds"] or seeds != context["seeds"]:
        raise ValueError(
            "Confirmatory supplemental training requires the complete registered "
            "three model, four context, five seed matrix. Partial runs are exploratory "
            "and cannot be launched through this confirmatory runner."
        )

    base = context["base_config"]
    training = base["training"]
    data_cfg = base["data"]["mitbih"]
    batch_size = int(training.get("micro_batch_size", 32))
    effective_batch = int(training.get("effective_batch_size", 128))
    accumulation = max(1, math.ceil(effective_batch / batch_size))
    normal_cap = int(data_cfg.get("epoch_cap_n", 20000))
    root = supplemental_root(base)
    ledger = root / "runs.csv"
    inventory = read_supplemental_gate(context, "G2_capacity")["models"]

    for model_name in models:
        for context_key in supplemental_context_keys(context, model_name):
            window = supplemental_reference_window(context, model_name, context_key)
            context_behavior = (
                "context_invariant"
                if context_key == "context_independent"
                else "context_dependent"
            )
            for seed in seeds:
                run_label = (
                    "context_independent"
                    if context_key == "context_independent"
                    else f"{window:g}s"
                )
                run_id = f"supplemental_{model_name}_{run_label}_seed{seed}_{context['protocol']}"
                paths = _artifact_paths(root, run_id)
                _assert_new_run(paths, ledger, run_id)
                set_seed(seed)

                train_ds = build_supplemental_dataset(context, model_name, "train", window)
                validation_ds = build_supplemental_dataset(
                    context, model_name, "validation", window
                )
                train_loader = build_supplemental_loader(
                    train_ds, base, shuffle=True, seed=seed
                )
                validation_loader = build_supplemental_loader(
                    validation_ds, base, shuffle=False, seed=seed
                )
                class_weights = inverse_frequency_weights(
                    train_ds.labels,
                    len(context["primary_classes"]),
                    float(training.get("class_weight_clip", 20.0)),
                    normal_cap=normal_cap,
                )
                model = build_supplemental_model_for_context(context, model_name)
                capacity = inventory[model_name]
                parameters = int(sum(
                    parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad
                ))
                if parameters != int(capacity["trainable_parameters"]):
                    raise RuntimeError(
                        f"Supplemental model capacity changed for {model_name}: "
                        f"run={parameters}, G2={capacity['trainable_parameters']}."
                    )

                checkpoint = paths["checkpoint"]
                trainer = Trainer(
                    model,
                    learning_rate=selected_lrs[model_name],
                    weight_decay=float(training["weight_decay"]),
                    class_weights=class_weights,
                    gradient_clip=float(training["gradient_clip_norm"]),
                    accumulation_steps=accumulation,
                    warmup_fraction=float(training["warmup_fraction"]),
                    precision=str(training.get("mixed_precision", "auto")),
                )
                trained = trainer.fit(
                    train_loader,
                    validation_loader,
                    epochs=int(training["max_epochs"]),
                    patience=int(training["early_stopping_patience"]),
                    checkpoint_path=checkpoint,
                )

                paths["history"].parent.mkdir(parents=True, exist_ok=True)
                temporary_history = paths["history"].with_suffix(".csv.tmp")
                pd.DataFrame(trained["history"]).to_csv(temporary_history, index=False)
                temporary_history.replace(paths["history"])

                # The test dataset is instantiated only after validation has selected
                # and restored the best checkpoint.
                test_ds = build_supplemental_dataset(context, model_name, "test", window)
                test_loader = build_supplemental_loader(
                    test_ds, base, shuffle=False, seed=seed
                )
                metrics, outputs = evaluate_classifier(
                    model, test_loader, trainer.device, require_beat_identity=True
                )
                temporary_predictions = paths["predictions"].with_name(
                    f"{paths['predictions'].stem}.tmp.npz"
                )
                save_predictions(temporary_predictions, outputs)
                temporary_predictions.replace(paths["predictions"])

                metadata = {
                    "run_id": run_id,
                    "git_commit": context["git_commit"],
                    "base_config_sha256": context["base_config_sha256"],
                    "supplemental_config_sha256": context["supplemental_config_sha256"],
                    "protocol": context["protocol"],
                    "model": model_name,
                    "model_name": model.model_name,
                    "architecture": type(model).__name__,
                    "window_seconds": (
                        None if context_key == "context_independent" else float(window)
                    ),
                    "context_key": context_key,
                    "context_behavior": context_behavior,
                    "training_reference_window_seconds": float(window),
                    "seed": seed,
                    "learning_rate": selected_lrs[model_name],
                    "class_names": list(context["primary_classes"]),
                    "input_mode": {
                        "waveform": capacity["uses_waveform"],
                        "rr_features": capacity["uses_rr_features"],
                        "waveform_loaded": capacity["uses_waveform"],
                    },
                    "parameter_capacity": capacity,
                    "rr_feature_metadata_sha256": _metadata_digest(context),
                    "rr_feature_file_sha256": _rr_file_sha(context, "train", model_name),
                    "rr_feature_files": (
                        {
                            split: _rr_file_sha(context, split, model_name)
                            for split in ("train", "validation", "test")
                        }
                        if capacity["uses_rr_features"] else {}
                    ),
                    "rr_deployment_status": (
                        context["rr_metadata"]["deployment_status"]
                        if capacity["uses_rr_features"] else "not_used"
                    ),
                    "test_examples": len(test_ds),
                    "test_support": metrics["support"],
                    "training": trained,
                    "checkpoint": str(checkpoint),
                    "history": str(paths["history"]),
                    "predictions": str(paths["predictions"]),
                    "hardware": get_hardware_info(),
                }
                write_json_atomic(paths["metadata"], metadata)

                length_samples = (
                    0 if context_key == "context_independent"
                    else int(round(window * data_cfg["sampling_rate"]))
                )
                patch = int(base["model"].get("patch_size", 8))
                tokens = (
                    0 if context_key == "context_independent"
                    else int(math.ceil(length_samples / patch))
                )
                f1 = metrics["f1"]
                precision = metrics["precision"]
                recall = metrics["recall"]
                row = {
                    "run_id": run_id,
                    "timestamp": utc_timestamp(),
                    "git_commit": context["git_commit"],
                    "protocol": context["protocol"],
                    "dataset": "MIT-BIH",
                    "task": "supplemental four class N/S/V/F beat classification",
                    "model": model_name,
                    "model_display_name": model.model_name,
                    "architecture": type(model).__name__,
                    "window_s": context_key,
                    "context_behavior": context_behavior,
                    "sampling_rate_hz": int(data_cfg["sampling_rate"]),
                    "length_samples": length_samples,
                    "tokens": tokens,
                    "patch": (0 if context_key == "context_independent" else patch),
                    "seed": seed,
                    "lr": selected_lrs[model_name],
                    "effective_batch": effective_batch,
                    "params": parameters,
                    "epochs_run": trained["epochs_run"],
                    "best_epoch": trained["best_epoch"],
                    "val_macro_f1": trained["best_val_macro_f1"],
                    "test_macro_f1_4": metrics["macro_f1_4"],
                    "f1_N": f1["N"], "f1_S": f1["S"], "f1_V": f1["V"], "f1_F": f1["F"],
                    "prec_N": precision["N"], "prec_S": precision["S"],
                    "prec_V": precision["V"], "prec_F": precision["F"],
                    "rec_N": recall["N"], "rec_S": recall["S"],
                    "rec_V": recall["V"], "rec_F": recall["F"],
                    "support_N": metrics["support"]["N"],
                    "support_S": metrics["support"]["S"],
                    "support_V": metrics["support"]["V"],
                    "support_F": metrics["support"]["F"],
                    "train_time_s": trained["train_time_s"],
                    "epoch_time_s": trained["mean_epoch_time_s"],
                    "train_epoch_time_s": trained["mean_train_epoch_time_s"],
                    "train_samples_per_epoch": trained["mean_samples_per_epoch"],
                    "train_throughput_sps": trained["mean_train_throughput_sps"],
                    "gpu": get_hardware_info()["gpu"],
                    "precision_mode": trained["precision_mode"],
                    "uses_waveform": capacity["uses_waveform"],
                    "uses_rr_features": capacity["uses_rr_features"],
                    "rr_deployment_status": metadata["rr_deployment_status"],
                    "rr_feature_metadata_sha256": metadata["rr_feature_metadata_sha256"],
                    "base_config_sha256": context["base_config_sha256"],
                    "supplemental_config_sha256": context["supplemental_config_sha256"],
                }
                append_csv_row(ledger, row, SUPPLEMENTAL_RUN_COLUMNS)
                print(run_id, metrics["macro_f1_4"], trained["best_val_macro_f1"])


if __name__ == "__main__":
    main()
