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
SUPPLEMENTAL_SEEDS = (0, 1, 2, 3, 4)
SUPPLEMENTAL_CONTEXT_KEYS = {
    "multiscale_cnn": tuple(format(float(value), "g") for value in SUPPLEMENTAL_WINDOWS),
    "multiscale_cnn_rr": tuple(format(float(value), "g") for value in SUPPLEMENTAL_WINDOWS),
    "rr_only": ("context_independent",),
}
SUPPLEMENTAL_LR_SELECTION_KEYS = {
    "multiscale_cnn": "3",
    "multiscale_cnn_rr": "3",
    "rr_only": "context_independent",
}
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
    expected_contexts = {
        name: list(keys) for name, keys in SUPPLEMENTAL_CONTEXT_KEYS.items()
    }
    if report.get("contexts_by_model") != expected_contexts:
        raise RuntimeError("G5 context metadata differs from the registered supplemental context map.")
    if report.get("learning_rate_selection_key_by_model") != SUPPLEMENTAL_LR_SELECTION_KEYS:
        raise RuntimeError("G5 learning rate selection keys differ from the registered context map.")
    for name in SUPPLEMENTAL_WAVEFORM_MODELS:
        if set(measurements[name]) != set(SUPPLEMENTAL_CONTEXT_KEYS[name]):
            raise RuntimeError(f"G5 lacks a complete four context timing grid for {name}.")
    if set(measurements["rr_only"]) != set(SUPPLEMENTAL_CONTEXT_KEYS["rr_only"]):
        raise RuntimeError(
            "RR only is context independent and must be measured once at its three second loader reference."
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



def supplemental_root(base_config: dict) -> Path:
    return Path(base_config["paths"]["results"]) / "supplemental"


def gate_report_path(context: dict, gate_name: str) -> Path:
    if gate_name not in {"G2_capacity", "G3_overfit", "G4_compute", "G4_approval", "G5_learning_rates"}:
        raise ValueError(f"Unknown supplemental gate {gate_name!r}.")
    return supplemental_root(context["base_config"]) / "gates" / f"{gate_name}.json"


def load_supplemental_context(
    base_config_path: str | Path = "configs/base.yaml",
    supplemental_config_path: str | Path = "configs/supplemental.yaml",
    require_g1: bool = True,
    require_rr: bool = True,
) -> dict:
    """Load the separate supplemental protocol and bind it to G1 and RR artifacts."""
    base_config_path = Path(base_config_path)
    supplemental_config_path = Path(supplemental_config_path)
    if not base_config_path.is_file() or not supplemental_config_path.is_file():
        raise FileNotFoundError("Both base and supplemental YAML configurations must exist.")
    base = load_yaml(base_config_path)
    supplemental = load_yaml(supplemental_config_path)
    protocol = str(base.get("protocol", "strict_subject"))
    if protocol != "strict_subject" or supplemental.get("protocol") != protocol:
        raise ValueError("Supplemental runs require matching strict_subject protocol settings.")
    models = tuple(str(value) for value in supplemental.get("models", ()))
    if models != SUPPLEMENTAL_MODEL_NAMES:
        raise ValueError(
            f"Supplemental config must list exactly all three models in order: {SUPPLEMENTAL_MODEL_NAMES}."
        )
    primary_classes = tuple(base["data"]["mitbih"]["primary_classes"])
    if primary_classes != AAMI_MACRO_CLASSES:
        raise ValueError("Supplemental controls require the registered N, S, V, F class order.")
    windows = tuple(float(value) for value in supplemental.get("windows_seconds", ()))
    if windows != SUPPLEMENTAL_WINDOWS:
        raise ValueError(f"Supplemental waveform context list must be {SUPPLEMENTAL_WINDOWS}.")
    seeds = tuple(int(value) for value in supplemental.get("seeds", ()))
    if seeds != SUPPLEMENTAL_SEEDS:
        raise ValueError(
            "Supplemental training seeds must exactly match the registered matrix "
            f"{SUPPLEMENTAL_SEEDS}; the matrix runner and analysis use these fixed seed IDs."
        )
    independent = tuple(str(value) for value in supplemental.get("context_independent_models", ()))
    if independent != ("rr_only",):
        raise ValueError("Only rr_only may be registered as context independent.")
    reference_window = float(
        supplemental.get("context_independent_reference_window_seconds", 0.0)
    )
    selection_window = float(supplemental.get("learning_rate_selection_window_seconds", -1.0))
    if reference_window != selection_window or reference_window not in windows:
        raise ValueError("RR only reference and learning rate selection windows must match a registered window.")
    learning_rates = tuple(float(value) for value in supplemental.get("learning_rate_grid", ()))
    if (
        len(learning_rates) < 2
        or len(learning_rates) != len(set(learning_rates))
        or any(not np.isfinite(value) or value <= 0 for value in learning_rates)
    ):
        raise ValueError("Supplemental learning rate grid must contain unique positive finite values.")
    selection_seed = int(supplemental.get("learning_rate_selection_seed", -1))
    if selection_seed not in seeds:
        raise ValueError("Supplemental learning rate selection seed must be in the registered seed set.")

    context = {
        "base_config_path": base_config_path,
        "supplemental_config_path": supplemental_config_path,
        "base_config": base,
        "supplemental_config": supplemental,
        "base_config_sha256": sha256_file(base_config_path),
        "supplemental_config_sha256": sha256_file(supplemental_config_path),
        "git_commit": get_git_commit(),
        "protocol": protocol,
        "models": models,
        "windows_seconds": windows,
        "seeds": seeds,
        "primary_classes": primary_classes,
        "context_independent_models": independent,
        "context_independent_reference_window_seconds": reference_window,
        "learning_rate_grid": learning_rates,
        "learning_rate_selection_seed": selection_seed,
        "results_root": Path(base["paths"]["results"]),
        "supplemental_root": supplemental_root(base),
    }
    index_path = Path(base["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    if require_g1:
        validate_g1_data_approval(base_config_path, base, index_path)
        g1_path = Path(base["paths"]["results"]) / "gates" / "G1_data_approval.json"
        if not g1_path.is_file():
            raise FileNotFoundError(f"G1 approval is missing: {g1_path}")
        context["g1_approval_path"] = g1_path
        context["g1_approval_sha256"] = sha256_file(g1_path)
    if require_rr:
        rr_artifacts = validate_rr_feature_artifacts(base_config_path, base, index_path)
        context["rr_artifacts"] = rr_artifacts
        context["rr_feature_metadata_sha256"] = rr_artifacts["metadata_sha256"]
    return context


def supplemental_context_keys(context: dict, model_name: str) -> tuple[str, ...]:
    if model_name not in context["models"]:
        raise ValueError(f"Unknown supplemental model {model_name!r}.")
    if model_name in context["context_independent_models"]:
        return ("context_independent",)
    windows = context.get("windows_seconds")
    if windows is None:
        supplemental_config = context.get("supplemental_config", {})
        windows = supplemental_config.get("windows_seconds", SUPPLEMENTAL_WINDOWS)
    return tuple(format(float(value), "g") for value in windows)


def supplemental_reference_window(context: dict, model_name: str, context_key: str) -> float:
    if context_key not in supplemental_context_keys(context, model_name):
        raise ValueError(
            f"Context {context_key!r} is not registered for supplemental model {model_name!r}."
        )
    if context_key == "context_independent":
        supplemental_cfg = context.get("supplemental_config", {})
        reference_window = context.get(
            "context_independent_reference_window_seconds",
            supplemental_cfg.get(
                "context_independent_reference_window_seconds",
                supplemental_cfg.get("learning_rate_selection_window_seconds"),
            ),
        )
        if reference_window is None:
            raise ValueError("The context independent RR reference window is not configured.")
        return float(reference_window)
    return float(context_key)


def balanced_indices(labels: np.ndarray, samples_per_class: int, seed: int = 0) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    samples_per_class = int(samples_per_class)
    if labels.ndim != 1 or samples_per_class < 1:
        raise ValueError("labels must be one dimensional and samples_per_class positive.")
    rng = np.random.default_rng(int(seed))
    selected = []
    for class_id, class_name in enumerate(AAMI_MACRO_CLASSES):
        available = np.flatnonzero(labels == class_id)
        if available.size < samples_per_class:
            raise ValueError(
                f"Class {class_name} has {available.size} training examples, "
                f"fewer than requested {samples_per_class}."
            )
        selected.append(rng.choice(available, size=samples_per_class, replace=False))
    indices = np.concatenate(selected).astype(np.int64, copy=False)
    rng.shuffle(indices)
    return indices


def build_supplemental_model_for_context(context: dict, model_name: str):
    if model_name not in context["models"]:
        raise ValueError(f"Unknown supplemental model {model_name!r}.")
    from ecgstudy.models.supplemental import build_supplemental_model
    supplemental_cfg = context.get("supplemental_config", {})
    model_section = supplemental_cfg.get("model")
    if model_section is None:
        model_section = context.get("base_config", {}).get("model", {})
    model_config = {"model": model_section}
    return build_supplemental_model(
        model_name,
        model_config,
        num_classes=len(context["primary_classes"]),
    )


def supplemental_capacity_inventory(context: dict) -> dict:
    inventory = {}
    for model_name in context["models"]:
        model = build_supplemental_model_for_context(context, model_name)
        parameters = [
            parameter for parameter in model.parameters()
        ]
        trainable = [parameter for parameter in parameters if parameter.requires_grad]
        inventory[model_name] = {
            "model_name": str(model.model_name),
            "trainable_parameters": int(sum(p.numel() for p in trainable)),
            "registered_parameters": int(sum(p.numel() for p in parameters)),
            "num_classes": int(len(context["primary_classes"])),
            "uses_waveform": model_name != "rr_only",
            "uses_rr_features": model_name != "multiscale_cnn",
            "context_behavior": "context_invariant" if model_name in context["context_independent_models"] else "context_dependent",
            "contexts": list(supplemental_context_keys(context, model_name)),
        }
    return inventory


def write_supplemental_gate(context: dict, gate_name: str, report: dict) -> Path:
    path = gate_report_path(context, gate_name)
    payload = {
        **report,
        "gate": gate_name,
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "g1_approval_sha256": context.get("g1_approval_sha256"),
        "rr_feature_metadata_sha256": context.get("rr_feature_metadata_sha256"),
    }
    write_json_atomic(path, payload)
    return path


def read_supplemental_gate(
    context: dict,
    gate_name: str,
    expected_status: str | None = None,
) -> dict:
    path = gate_report_path(context, gate_name)
    if not path.is_file():
        raise FileNotFoundError(f"Supplemental gate {gate_name} is missing: {path}.")
    report = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "gate": gate_name,
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "g1_approval_sha256": context.get("g1_approval_sha256"),
        "rr_feature_metadata_sha256": context.get("rr_feature_metadata_sha256"),
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(f"Supplemental gate {gate_name} has stale {key} provenance.")
    if expected_status is not None and report.get("status") != expected_status:
        raise RuntimeError(
            f"Supplemental gate {gate_name} status is {report.get('status')!r}, "
            f"expected {expected_status!r}."
        )
    return report


def read_supplemental_g4_approval(context: dict) -> dict:
    """Require G4 approval to match its measured report and its G2 and G3 parents."""
    approval = read_supplemental_gate(
        context,
        "G4_approval",
        expected_status="approved_after_measured_budget_review",
    )
    g2_path = gate_report_path(context, "G2_capacity")
    g3_path = gate_report_path(context, "G3_overfit")
    measured_path = gate_report_path(context, "G4_compute")
    for path, name in (
        (g2_path, "G2 capacity"),
        (g3_path, "G3 overfit"),
        (measured_path, "G4 measurement"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Supplemental {name} report is missing: {path}")
    g2 = read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    g3 = read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    measured = read_supplemental_gate(
        context, "G4_compute", expected_status="measured_not_approved"
    )
    current_hashes = {
        "g2_capacity_sha256": sha256_file(g2_path),
        "g3_overfit_sha256": sha256_file(g3_path),
        "g4_compute_report_sha256": sha256_file(measured_path),
    }
    for key, digest in current_hashes.items():
        if measured.get(key) != digest and key != "g4_compute_report_sha256":
            raise RuntimeError(
                f"G4 measurement has stale {key} provenance. Remeasure the current G2 and G3 gates."
            )
        if approval.get(key) != digest:
            raise RuntimeError(
                f"G4 approval has stale {key} provenance. Review and approve the current G4 report."
            )
    if approval.get("approved_by_source_revision") != context["git_commit"]:
        raise RuntimeError("Supplemental G4 approval was written by a different source revision.")
    if approval.get("test_records_touched") is not False or measured.get("test_records_touched") is not False:
        raise RuntimeError("Supplemental G4 approval or measurement claims test data were accessed.")
    return approval


def build_supplemental_dataset(
    context: dict,
    model_name: str,
    split: str,
    window_seconds: float,
):
    if model_name not in context["models"]:
        raise ValueError(f"Unknown supplemental model {model_name!r}.")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test.")
    if model_name == "rr_only" and float(window_seconds) != float(
        context["context_independent_reference_window_seconds"]
    ):
        raise ValueError("RR only uses one context independent loader reference window.")
    base = context["base_config"]
    processed = Path(base["paths"]["processed_data"])
    index = processed / f"mitbih_index_{context['protocol']}.csv"
    rr_path = None
    if model_name != "multiscale_cnn":
        rr_path = context["rr_artifacts"]["split_artifacts"][split]["path"]
    return MITBIHWindowDataset(
        index,
        processed / "signals",
        split,
        float(window_seconds),
        int(base["data"]["mitbih"]["sampling_rate"]),
        include_classes=context["primary_classes"],
        rr_feature_csv=rr_path,
        include_waveform=model_name != "rr_only",
    )


def build_supplemental_loader(
    dataset,
    base_config: dict,
    shuffle: bool,
    seed: int,
    batch_size: int | None = None,
) -> DataLoader:
    training = base_config["training"]
    size = int(batch_size or training.get("micro_batch_size", 32))
    if size < 1:
        raise ValueError("Supplemental batch size must be positive.")
    if shuffle:
        sampler = EpochCappedSampler(
            dataset,
            normal_cap=int(base_config["data"]["mitbih"].get("epoch_cap_n", 20000)),
            seed=int(seed),
        )
        return DataLoader(
            dataset,
            batch_size=size,
            sampler=sampler,
            num_workers=int(training.get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
        )
    return DataLoader(
        dataset,
        batch_size=size,
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def validate_supplemental_learning_rate_payload(context: dict, payload: dict) -> dict[str, float]:
    if not isinstance(payload, dict):
        raise ValueError("Supplemental learning rate payload must be a mapping.")
    for field, expected in (
        ("git_commit", context["git_commit"]),
        ("base_config_sha256", context["base_config_sha256"]),
        ("supplemental_config_sha256", context["supplemental_config_sha256"]),
    ):
        if payload.get(field) != expected:
            raise RuntimeError(f"Supplemental learning rate payload has stale {field}.")
    if set(payload.get("models", {})) != set(context["models"]):
        raise ValueError("Learning rate payload must contain exactly all three models.")
    if payload.get("learning_rate_grid") != list(context["learning_rate_grid"]):
        raise RuntimeError("Learning rate payload has a stale learning rate grid.")
    supplemental_config = context.get("supplemental_config", {})
    expected_window = float(
        supplemental_config.get(
            "learning_rate_selection_window_seconds",
            context.get("learning_rate_selection_window_seconds", 3.0),
        )
    )
    if float(payload.get("selection_window_seconds", -1)) != expected_window:
        raise RuntimeError("Learning rate payload has a stale selection window.")
    expected_selection_seed = int(
        supplemental_config.get(
            "learning_rate_selection_seed",
            context.get("learning_rate_selection_seed", 0),
        )
    )
    if int(payload.get("selection_seed", -1)) != expected_selection_seed:
        raise RuntimeError("Learning rate payload has a stale selection seed.")
    if payload.get("validation_only") is not True or payload.get("test_records_touched") is not False:
        raise RuntimeError("Learning rate selection must use validation only and not touch test records.")
    if "supplemental_root" in context:
        g4_approval_path = gate_report_path(context, "G4_approval")
        read_supplemental_g4_approval(context)
        if payload.get("g4_approval_sha256") != sha256_file(g4_approval_path):
            raise RuntimeError("Supplemental learning rates were selected against a different G4 approval.")
    elif "g4_approval_sha256" in context:
        if payload.get("g4_approval_sha256") != context["g4_approval_sha256"]:
            raise RuntimeError("Supplemental learning rates were selected against a different G4 approval.")
    expected_contexts = {
        name: list(supplemental_context_keys(context, name)) for name in context["models"]
    }
    if payload.get("contexts_by_model") != expected_contexts:
        raise RuntimeError("Learning rate payload has stale context metadata.")
    expected_loader_windows = {
        name: supplemental_reference_window(
            context,
            name,
            "context_independent" if name in context["context_independent_models"]
            else format(expected_window, "g"),
        )
        for name in context["models"]
    }
    if payload.get("selection_loader_window_seconds") != expected_loader_windows:
        raise RuntimeError("Learning rate payload has invalid loader reference windows.")
    selected = {}
    for name in context["models"]:
        trials = payload["models"][name].get("trials", [])
        if len(trials) != len(context["learning_rate_grid"]):
            raise RuntimeError(f"Learning rate trial grid is incomplete for {name}.")
        by_lr = {}
        for trial in trials:
            lr = float(trial["learning_rate"])
            score = float(trial["best_validation_macro_f1"])
            if lr in by_lr or lr not in context["learning_rate_grid"] or not np.isfinite(score):
                raise RuntimeError(f"Invalid learning rate trial for {name}.")
            by_lr[lr] = score
        if set(by_lr) != set(context["learning_rate_grid"]):
            raise RuntimeError(f"Learning rate trials do not cover the exact grid for {name}.")
        best_score = max(by_lr.values())
        expected_lr = min(lr for lr, score in by_lr.items() if score == best_score)
        selected_lr = float(payload["models"][name]["learning_rate"])
        if not np.isclose(selected_lr, expected_lr):
            if by_lr.get(selected_lr) == best_score:
                raise ValueError(f"Tied validation scores must prefer the lower learning rate for {name}.")
            raise RuntimeError(f"Selected learning rate does not match validation trials for {name}.")
        selected[name] = selected_lr
    return selected


def calculate_supplemental_upper_bounds(
    report: dict,
    max_epochs: int,
    seed_count: int,
    lr_count: int,
) -> dict:
    if any(int(value) < 1 for value in (max_epochs, seed_count, lr_count)):
        raise ValueError("Epoch, seed, and learning rate counts must be positive.")
    expected_contexts = SUPPLEMENTAL_CONTEXT_KEYS
    models = tuple(report.get("models", ()))
    contexts = report.get("contexts_by_model", {})
    if set(models) != set(SUPPLEMENTAL_MODEL_NAMES) or any(
        tuple(contexts.get(name, ())) != expected_contexts[name]
        for name in SUPPLEMENTAL_MODEL_NAMES
    ):
        raise ValueError("Supplemental model contexts do not match the registered fitted conditions.")
    expected_lr_keys = SUPPLEMENTAL_LR_SELECTION_KEYS
    if report.get("learning_rate_selection_key_by_model") != expected_lr_keys:
        raise ValueError("Supplemental learning rate selection keys do not match model contexts.")
    measurements = report.get("window_measurements", {})
    if set(measurements) != set(SUPPLEMENTAL_MODEL_NAMES):
        raise ValueError("Supplemental timing measurements do not match the model set.")
    per_condition = {}
    lr_seconds = 0.0
    main_seconds = 0.0
    for name in SUPPLEMENTAL_MODEL_NAMES:
        if set(measurements[name]) != set(expected_contexts[name]):
            raise ValueError("Supplemental timing cells do not match their registered context maps.")
        for key in expected_contexts[name]:
            cell = measurements[name][key]
            if cell.get("status") != "completed":
                raise ValueError(f"Supplemental timing is incomplete for {name} at {key}.")
            seconds = _require_positive(cell.get("epoch_time_s"), f"{name} {key} epoch time")
            _require_positive(cell.get("peak_allocated_mb"), f"{name} {key} peak memory")
            per_condition[f"{name}:{key}"] = seconds
            main_seconds += seconds * int(max_epochs) * int(seed_count)
            if key == expected_lr_keys[name]:
                lr_seconds += seconds * int(max_epochs) * int(lr_count)
    return {
        "per_model_window_seconds": per_condition,
        "main_matrix_seconds_upper_bound": float(main_seconds),
        "learning_rate_selection_seconds_upper_bound": float(lr_seconds),
        "unique_fitted_condition_count": len(per_condition),
    }


def read_supplemental_context_from_gate(context: dict, gate_name: str) -> dict:
    return read_supplemental_gate(context, gate_name)
