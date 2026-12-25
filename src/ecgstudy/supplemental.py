"""Shared provenance, data, and compute gate helpers for supplemental ECG controls."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ecgstudy.data.datasets import EpochCappedSampler, MITBIHWindowDataset
from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.data.rr_features import RR_FEATURE_NAMES
from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.train import inverse_frequency_weights
from ecgstudy.utils import get_git_commit, load_yaml, sha256_file, write_json_atomic


SUPPLEMENTAL_MODEL_NAMES = (
    "multiscale_cnn",
    "multiscale_cnn_rr",
    "rr_only",
)
SUPPLEMENTAL_WAVEFORM_MODELS = ("multiscale_cnn", "multiscale_cnn_rr")
SUPPLEMENTAL_WINDOWS = (0.8, 3.0, 6.0, 12.0)
SUPPLEMENTAL_TIER_WINDOWS = {
    "A": (0.8, 3.0, 6.0, 12.0),
    "B": (0.8, 3.0, 12.0),
    "C": (0.8, 3.0, 6.0),
}
SUPPLEMENTAL_LEDGER_COLUMNS = [
    "run_id", "timestamp", "git_commit", "config_sha256",
    "rr_feature_metadata_sha256", "protocol", "dataset", "task",
    "model", "window_s", "seed", "learning_rate", "params",
    "epochs_run", "best_epoch", "val_macro_f1", "test_macro_f1_4",
    "f1_N", "f1_S", "f1_V", "f1_F",
    "support_N", "support_S", "support_V", "support_F",
    "train_time_s", "epoch_time_s", "train_throughput_sps",
    "gpu", "precision_mode", "test_examples", "run_directory",
]


def _require_positive(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return result


def validate_rr_feature_artifacts(
    config_path: str | Path,
    config: dict,
    index_path: str | Path,
) -> dict:
    """Validate current RR files, exact beat identities, and train only scaling provenance."""
    index_path = Path(index_path)
    if not index_path.is_file():
        raise FileNotFoundError(f"Processed MIT-BIH index is missing: {index_path}")
    protocol = str(config.get("protocol", "strict_subject"))
    data_cfg = config["data"]["mitbih"]
    classes = tuple(data_cfg["primary_classes"])
    if classes != tuple(AAMI_MACRO_CLASSES):
        raise ValueError(
            "Supplemental RR controls require the registered N, S, V, F target order."
        )
    expected_commit = get_git_commit()
    config_hash = sha256_file(config_path)
    processed_root = Path(config["paths"]["processed_data"])
    rr_root = processed_root / "rr_features"
    metadata_path = rr_root / f"rr_feature_metadata_{protocol}.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"RR feature metadata is missing: {metadata_path}. "
            "Run scripts/prepare_rr_features.py after G1 approval."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    required_metadata = {
        "git_commit": expected_commit,
        "config_sha256": config_hash,
        "protocol": protocol,
        "combined_index_sha256": sha256_file(index_path),
        "scaler_fit_split": "train",
        "annotation_symbols_or_labels_used_as_features": False,
        "q_annotations_used_as_timing_landmarks": True,
        "uses_following_rr": True,
        "causal": False,
        "deployment_status": "oracle, offline, annotation assisted",
    }
    for field, expected in required_metadata.items():
        if metadata.get(field) != expected:
            raise RuntimeError(
                f"RR feature metadata field {field!r} is stale or invalid: "
                f"expected {expected!r}, received {metadata.get(field)!r}."
            )
    if tuple(metadata.get("feature_names", ())) != RR_FEATURE_NAMES:
        raise RuntimeError("RR feature metadata does not match the current nine feature schema.")
    if tuple(metadata.get("target_classes", ())) != classes:
        raise RuntimeError("RR feature target classes do not match the N, S, V, F protocol.")
    if not isinstance(metadata.get("scaler"), dict):
        raise RuntimeError("RR feature metadata is missing its fitted training scaler.")
    if metadata["scaler"].get("scaling") != "training_only_median_iqr":
        raise RuntimeError("RR scaler is not recorded as training only median and IQR scaling.")
    if int(metadata["scaler"].get("fit_rows", 0)) < 1:
        raise RuntimeError("RR scaler has no recorded training fit rows.")

    split_artifacts = metadata.get("split_artifacts", {})
    if set(split_artifacts) != {"train", "validation", "test"}:
        raise RuntimeError("RR metadata must contain train, validation, and test artifacts.")
    validated = {}
    for split in ("train", "validation", "test"):
        split_index_path = index_path.with_name(
            f"{index_path.stem}_{split}{index_path.suffix}"
        )
        entry = split_artifacts[split]
        if not split_index_path.is_file():
            raise FileNotFoundError(f"Split isolated {split} index is missing.")
        if entry.get("split_index_file") != split_index_path.name:
            raise RuntimeError(f"RR {split} split index filename is stale.")
        split_hash = sha256_file(split_index_path)
        if entry.get("split_index_sha256") != split_hash:
            raise RuntimeError(f"RR {split} split index changed after feature generation.")

        file_name = str(entry.get("file", ""))
        if not file_name or Path(file_name).name != file_name:
            raise RuntimeError(f"RR {split} feature artifact has an invalid filename.")
        feature_path = rr_root / file_name
        if not feature_path.is_file():
            raise FileNotFoundError(f"RR {split} feature table is missing: {feature_path}")
        feature_hash = sha256_file(feature_path)
        if entry.get("sha256") != feature_hash:
            raise RuntimeError(f"RR {split} feature table hash does not match its metadata.")

        split_frame = pd.read_csv(split_index_path)
        target_frame = split_frame.loc[
            split_frame["label"].astype(str).isin(classes), ["record", "sample"]
        ].reset_index(drop=True)
        feature_frame = pd.read_csv(feature_path)
        required_columns = {"record", "sample", *RR_FEATURE_NAMES}
        missing = required_columns - set(feature_frame.columns)
        if missing:
            raise RuntimeError(
                f"RR {split} feature table is missing columns: {sorted(missing)}."
            )
        if feature_frame[["record", "sample"]].duplicated().any():
            raise RuntimeError(f"RR {split} feature table contains duplicate beat identities.")
        expected_identities = target_frame.to_numpy(dtype=np.int64, copy=True)
        try:
            observed_identities = feature_frame[["record", "sample"]].to_numpy(
                dtype=np.int64, copy=True
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(f"RR {split} feature identities are not integer keys.") from exc
        if not np.array_equal(observed_identities, expected_identities):
            raise RuntimeError(
                f"RR {split} feature identities are not exactly aligned to filtered target beats."
            )
        if int(entry.get("rows", -1)) != len(target_frame):
            raise RuntimeError(f"RR {split} row count differs from the target split.")
        values = feature_frame.loc[:, list(RR_FEATURE_NAMES)].to_numpy(dtype=np.float64)
        if values.shape != (len(target_frame), len(RR_FEATURE_NAMES)):
            raise RuntimeError(f"RR {split} feature values have an invalid shape.")
        if not np.isfinite(values).all() or not np.isin(values[:, -3:], (0.0, 1.0)).all():
            raise RuntimeError(f"RR {split} feature values or masks are invalid.")
        validated[split] = {
            "path": feature_path,
            "sha256": feature_hash,
            "rows": int(len(target_frame)),
            "identity_sha256": entry.get("target_identity_sha256", ""),
        }

    return {
        "metadata": metadata,
        "metadata_path": metadata_path,
        "metadata_sha256": sha256_file(metadata_path),
        "split_artifacts": validated,
        "rr_root": rr_root,
        "protocol": protocol,
        "classes": classes,
    }


def validate_supplemental_g5_report(
    report: dict,
    config_path: str | Path,
    config: dict,
    require_approved: bool = True,
) -> dict:
    """Validate the independent supplemental timing report against source and data revisions."""
    expected_commit = get_git_commit()
    config_hash = sha256_file(config_path)
    if report.get("gate") != "G5":
        raise ValueError("Supplemental compute report is not G5 evidence.")
    if report.get("git_commit") != expected_commit:
        raise RuntimeError("G5 report belongs to a different source revision.")
    if report.get("config_sha256") != config_hash:
        raise RuntimeError("G5 report belongs to a different configuration.")
    if report.get("test_records_touched") is not False:
        raise RuntimeError("G5 must never inspect test records.")
    expected_models = set(SUPPLEMENTAL_MODEL_NAMES)
    if set(report.get("models", {})) != expected_models:
        raise RuntimeError("G5 must time all three registered supplemental controls.")
    if set(report.get("window_measurements", {})) != expected_models:
        raise RuntimeError("G5 lacks a model by window measurement map.")

    windows = tuple(float(value) for value in report.get("windows_seconds", ()))
    if windows != SUPPLEMENTAL_WINDOWS:
        raise RuntimeError(
            f"G5 must contain all registered windows {SUPPLEMENTAL_WINDOWS}."
        )
    measurements = report["window_measurements"]
    for name in SUPPLEMENTAL_WAVEFORM_MODELS:
        if set(measurements[name]) != {str(float(value)) for value in SUPPLEMENTAL_WINDOWS}:
            raise RuntimeError(f"G5 lacks a complete four context timing grid for {name}.")
    if set(measurements["rr_only"]) != {str(3.0)}:
        raise RuntimeError(
            "RR only has no waveform context length and must be timed once at the three second reference."
        )

    for name, rows in measurements.items():
        for window_key, item in rows.items():
            context = f"{name} at {window_key}s"
            if item.get("status") != "completed":
                raise RuntimeError(f"G5 timing is incomplete for {context}.")
            _require_positive(item.get("epoch_time_s"), f"G5 epoch time for {context}")
            _require_positive(item.get("peak_allocated_mb"), f"G5 peak memory for {context}")

    if require_approved:
        if report.get("approved_by_source_revision") != expected_commit:
            raise RuntimeError("G5 approval was written by a different source revision.")
        if report.get("status") != "approved_after_supplemental_budget_review":
            raise RuntimeError("G5 supplemental compute budget has not been approved.")
        tier = report.get("approved_tier")
        if tier not in SUPPLEMENTAL_TIER_WINDOWS:
            raise RuntimeError("G5 has no valid approved supplemental tier.")
        expected_tier_windows = SUPPLEMENTAL_TIER_WINDOWS[tier]
        recorded = tuple(
            float(value)
            for value in report.get("tier_estimate", {}).get("selected_windows_seconds", ())
        )
        if recorded != expected_tier_windows:
            raise RuntimeError("G5 tier window list does not match its approved tier.")
    return report


def load_supplemental_gates(
    config_path: str | Path,
    config: dict,
    rr_artifacts: dict,
    require_approved: bool = True,
) -> tuple[dict, Path, str]:
    results_root = Path(config["paths"]["results"])
    gate_path = results_root / "gates" / "G5_supplemental_compute.json"
    if not gate_path.is_file():
        raise FileNotFoundError(
            f"G5 supplemental compute evidence is missing: {gate_path}."
        )
    report = json.loads(gate_path.read_text(encoding="utf-8"))
    validate_supplemental_g5_report(report, config_path, config, require_approved)
    current_rr_hash = rr_artifacts["metadata_sha256"]
    if report.get("rr_feature_metadata_sha256") != current_rr_hash:
        raise RuntimeError(
            "G5 timings were measured against different RR feature artifacts. Rerun G5."
        )
    g1_path = results_root / "gates" / "G1_data_approval.json"
    if not g1_path.is_file():
        raise FileNotFoundError("Current G1 data approval is missing.")
    if report.get("g1_approval_sha256") != sha256_file(g1_path):
        raise RuntimeError("G5 timings were measured against a different G1 data approval.")
    return report, gate_path, sha256_file(gate_path)


def load_supplemental_learning_rates(
    path: str | Path,
    config_path: str | Path,
    rr_artifacts: dict,
) -> tuple[dict, str]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(
            f"Supplemental learning rates are missing: {target}. "
            "Run scripts/select_supplemental_learning_rates.py first."
        )
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("git_commit") != get_git_commit():
        raise RuntimeError("Supplemental learning rates belong to a different source revision.")
    if payload.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Supplemental learning rates belong to a different configuration.")
    if payload.get("rr_feature_metadata_sha256") != rr_artifacts["metadata_sha256"]:
        raise RuntimeError("Supplemental learning rates use different RR feature artifacts.")
    if set(payload.get("models", {})) != set(SUPPLEMENTAL_MODEL_NAMES):
        raise RuntimeError("Supplemental learning rates must cover all three registered controls.")
    for name in SUPPLEMENTAL_MODEL_NAMES:
        _require_positive(
            payload["models"][name].get("learning_rate"),
            f"Selected supplemental learning rate for {name}",
        )
    return payload, sha256_file(target)


def build_supplemental_datasets(
    config: dict,
    index_path: str | Path,
    rr_artifacts: dict,
    model_name: str,
    window_seconds: float,
    split_names: tuple[str, ...] = ("train", "validation"),
) -> tuple[dict, dict]:
    """Construct only requested split datasets, with RR and waveform use explicit."""
    if model_name not in SUPPLEMENTAL_MODEL_NAMES:
        raise ValueError(f"Unknown supplemental model {model_name!r}.")
    data_cfg = config["data"]["mitbih"]
    protocol = str(config.get("protocol", "strict_subject"))
    processed_root = Path(config["paths"]["processed_data"])
    signal_dir = processed_root / "signals"
    uses_rr = model_name in {"multiscale_cnn_rr", "rr_only"}
    include_waveform = model_name != "rr_only"
    allowed_splits = {"train", "validation", "test"}
    requested_splits = tuple(split_names)
    if (
        not requested_splits
        or len(requested_splits) != len(set(requested_splits))
        or not set(requested_splits).issubset(allowed_splits)
    ):
        raise ValueError("split_names must be a non empty unique subset of train, validation and test.")
    if "train" not in requested_splits and "validation" not in requested_splits and requested_splits != ("test",):
        raise ValueError("Test only construction must request exactly the test split.")
    datasets = {}
    for split in requested_splits:
        feature_csv = None
        if uses_rr:
            feature_csv = rr_artifacts["split_artifacts"][split]["path"]
        datasets[split] = MITBIHWindowDataset(
            index_path,
            signal_dir,
            split,
            float(window_seconds),
            int(data_cfg["sampling_rate"]),
            include_classes=tuple(data_cfg["primary_classes"]),
            rr_feature_csv=feature_csv,
            include_waveform=include_waveform,
        )
    return datasets, {
        "uses_rr": uses_rr,
        "uses_waveform": include_waveform,
        "rr_feature_metadata_sha256": rr_artifacts["metadata_sha256"],
        "rr_split_hashes": {
            split: entry["sha256"] for split, entry in rr_artifacts["split_artifacts"].items()
        } if uses_rr else {},
    }


def build_supplemental_loaders(
    config: dict,
    datasets: dict,
    seed: int,
):
    """Build the same capped train distribution and deterministic validation loader."""
    from ecgstudy.data.datasets import EpochCappedSampler

    train_cfg = config["training"]
    data_cfg = config["data"]["mitbih"]
    batch_size = int(train_cfg.get("micro_batch_size", 32))
    effective_batch = int(train_cfg.get("effective_batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 0))
    train_sampler = EpochCappedSampler(
        datasets["train"],
        normal_cap=int(data_cfg.get("epoch_cap_n", 20000)),
        seed=int(seed),
    )
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=bool(torch.cuda.is_available()),
        ),
    }
    if "test" in datasets:
        loaders["test"] = DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=bool(torch.cuda.is_available()),
        )
    classes = len(tuple(data_cfg["primary_classes"]))
    weights = inverse_frequency_weights(
        datasets["train"].labels,
        classes,
        float(train_cfg.get("class_weight_clip", 20.0)),
        normal_cap=int(data_cfg.get("epoch_cap_n", 20000)),
    )
    return loaders, weights, {
        "batch_size": batch_size,
        "effective_batch_size": effective_batch,
        "accumulation_steps": max(1, math.ceil(effective_batch / batch_size)),
        "class_weights": weights.tolist(),
    }
