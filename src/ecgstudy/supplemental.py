"""Separate preparation, provenance and gating for supplemental ECG baselines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecgstudy.data.datasets import EpochCappedSampler, MITBIHWindowDataset
from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.models.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    build_supplemental_model,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    get_git_commit,
    load_yaml,
    sha256_file,
    write_json_atomic,
)


def supplemental_root(base_config: dict) -> Path:
    return Path(base_config["paths"]["results"]) / "supplemental"


def gate_directory(base_config: dict) -> Path:
    return supplemental_root(base_config) / "gates"


def load_supplemental_context(
    base_config_path: str | Path = "configs/base.yaml",
    supplemental_config_path: str | Path = "configs/supplemental.yaml",
    require_g1: bool = True,
    require_rr: bool = True,
) -> dict[str, Any]:
    """Load and validate all fixed inputs for the separate supplemental study."""
    base_path = Path(base_config_path)
    supplemental_path = Path(supplemental_config_path)
    if not base_path.is_file() or not supplemental_path.is_file():
        raise FileNotFoundError("Both base and supplemental configuration files are required.")
    base = load_yaml(base_path)
    supplemental = load_yaml(supplemental_path)
    protocol = str(base.get("protocol", ""))
    if protocol != "strict_subject" or supplemental.get("protocol") != protocol:
        raise ValueError("Supplemental baselines require the strict_subject protocol.")
    data_cfg = base["data"]["mitbih"]
    classes = tuple(data_cfg.get("primary_classes", ()))
    if classes != AAMI_MACRO_CLASSES:
        raise ValueError("Supplemental models require the primary N, S, V, F class order.")
    names = tuple(supplemental.get("models", ()))
    if names != SUPPLEMENTAL_MODEL_NAMES:
        raise ValueError(
            f"Supplemental model order must be {SUPPLEMENTAL_MODEL_NAMES}, received {names}."
        )
    windows = tuple(float(value) for value in supplemental.get("windows_seconds", ()))
    if windows != (0.8, 3.0, 6.0, 12.0):
        raise ValueError("Supplemental windows must be exactly 0.8, 3, 6 and 12 seconds.")
    context_independent_models = tuple(
        str(value) for value in supplemental.get("context_independent_models", ())
    )
    if context_independent_models != ("rr_only",):
        raise ValueError(
            "Only rr_only is context independent because it receives no waveform input."
        )
    context_independent_reference_window = float(
        supplemental.get("context_independent_reference_window_seconds", float("nan"))
    )
    if context_independent_reference_window not in windows:
        raise ValueError(
            "The context independent RR reference window must be one of the registered windows."
        )
    seeds = tuple(int(value) for value in supplemental.get("seeds", ()))
    if seeds != (0, 1, 2, 3, 4):
        raise ValueError("Supplemental confirmatory runs require seeds 0, 1, 2, 3 and 4.")
    learning_rates = tuple(
        float(value) for value in supplemental.get("learning_rate_grid", ())
    )
    if not learning_rates or len(learning_rates) != len(set(learning_rates)):
        raise ValueError("Supplemental learning rate grid must be non-empty and unique.")
    if any(not np.isfinite(value) or value <= 0 for value in learning_rates):
        raise ValueError("Supplemental learning rates must be finite and positive.")

    current_commit = get_git_commit()
    if not current_commit or current_commit == "unknown":
        raise RuntimeError("Supplemental experiments require an exact source revision.")
    base_hash = sha256_file(base_path)
    supplemental_hash = sha256_file(supplemental_path)
    processed_dir = Path(base["paths"]["processed_data"])
    index_path = processed_dir / f"mitbih_index_{protocol}.csv"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Missing strict subject index {index_path}. Run preprocessing first."
        )

    g1_path = Path(base["paths"]["results"]) / "gates" / "G1_data_approval.json"
    if require_g1:
        from ecgstudy.experiment import validate_g1_data_approval

        validate_g1_data_approval(base_path, base, index_path)
        if not g1_path.is_file():
            raise FileNotFoundError("Fresh primary G1 data review is required.")

    rr_metadata = None
    rr_directory = processed_dir / "rr_features"
    rr_metadata_path = rr_directory / f"rr_feature_metadata_{protocol}.json"
    if require_rr:
        if not rr_metadata_path.is_file():
            raise FileNotFoundError(
                "RR feature artifacts are missing. Run scripts/prepare_rr_features.py."
            )
        rr_metadata = json.loads(rr_metadata_path.read_text(encoding="utf-8"))
        if rr_metadata.get("git_commit") != current_commit:
            raise RuntimeError("RR feature artifacts belong to a different code revision.")
        if rr_metadata.get("config_sha256") != base_hash:
            raise RuntimeError("RR feature artifacts belong to a different base configuration.")
        if rr_metadata.get("combined_index_sha256") != sha256_file(index_path):
            raise RuntimeError("RR feature artifacts belong to a different combined index.")
        if rr_metadata.get("protocol") != protocol:
            raise RuntimeError("RR feature artifact protocol does not match strict_subject.")
        if tuple(rr_metadata.get("target_classes", ())) != classes:
            raise RuntimeError("RR feature artifacts do not use the registered four classes.")
        if rr_metadata.get("scaler_fit_split") != "train":
            raise RuntimeError("RR standardizer must be fitted on training beats only.")
        if rr_metadata.get("deployment_status") != "oracle, offline, annotation assisted":
            raise RuntimeError("RR feature deployment semantics are missing or changed.")
        semantics = rr_metadata.get("feature_semantics", {})
        if (
            semantics.get("annotation_labels_used_as_feature_values") is not False
            or semantics.get("q_annotations_used_as_timing_landmarks") is not True
            or semantics.get("normalization_fit_split") != "train"
        ):
            raise RuntimeError("RR feature provenance or train only scaling metadata is invalid.")
        for split in ("train", "validation", "test"):
            artifact = rr_metadata.get("split_artifacts", {}).get(split)
            if not isinstance(artifact, dict):
                raise RuntimeError(f"RR feature metadata is missing the {split} split.")
            feature_path = rr_directory / str(artifact.get("file", ""))
            split_index_path = processed_dir / str(artifact.get("split_index_file", ""))
            if not feature_path.is_file() or sha256_file(feature_path) != artifact.get("sha256"):
                raise RuntimeError(f"RR {split} feature artifact is missing or has changed.")
            if (
                not split_index_path.is_file()
                or sha256_file(split_index_path) != artifact.get("split_index_sha256")
            ):
                raise RuntimeError(f"RR {split} split index is missing or has changed.")

    return {
        "base_config": base,
        "supplemental_config": supplemental,
        "base_config_path": base_path,
        "supplemental_config_path": supplemental_path,
        "base_config_sha256": base_hash,
        "supplemental_config_sha256": supplemental_hash,
        "git_commit": current_commit,
        "protocol": protocol,
        "primary_classes": classes,
        "models": names,
        "windows_seconds": windows,
        "context_independent_models": context_independent_models,
        "context_independent_reference_window_seconds": context_independent_reference_window,
        "seeds": seeds,
        "learning_rate_grid": learning_rates,
        "processed_dir": processed_dir,
        "index_path": index_path,
        "signal_dir": processed_dir / "signals",
        "rr_directory": rr_directory,
        "rr_metadata_path": rr_metadata_path,
        "rr_metadata": rr_metadata,
        "g1_path": g1_path,
        "supplemental_root": supplemental_root(base),
        "gate_directory": gate_directory(base),
    }




def supplemental_context_keys(
    context: dict[str, Any],
    model_name: str,
) -> tuple[str, ...]:
    """Return actual fitted contexts, excluding redundant RR-only repetitions."""
    if model_name not in context["models"]:
        raise ValueError(f"Unknown supplemental model: {model_name}")
    if model_name in context["context_independent_models"]:
        return ("context_independent",)
    return tuple(format(float(value), "g") for value in context["windows_seconds"])


def supplemental_reference_window(
    context: dict[str, Any],
    model_name: str,
    context_key: str,
) -> float:
    """Resolve the window used to construct a dataset for one model context key."""
    if context_key == "context_independent":
        if model_name not in context["context_independent_models"]:
            raise ValueError(f"{model_name} cannot use a context independent run key.")
        return float(context["context_independent_reference_window_seconds"])
    window = float(context_key)
    if window not in context["windows_seconds"]:
        raise ValueError(f"Unregistered supplemental waveform context: {context_key}")
    if model_name in context["context_independent_models"]:
        raise ValueError(f"{model_name} must use its context independent run key.")
    return window


def rr_feature_path(context: dict[str, Any], split: str) -> Path:
    metadata = context.get("rr_metadata")
    if not isinstance(metadata, dict):
        raise RuntimeError("Validated RR feature metadata is required for this model.")
    try:
        filename = metadata["split_artifacts"][split]["file"]
    except KeyError as exc:
        raise ValueError(f"RR feature metadata has no {split} artifact.") from exc
    return context["rr_directory"] / str(filename)


def build_supplemental_dataset(
    context: dict[str, Any],
    model_name: str,
    split: str,
    window_seconds: float,
) -> MITBIHWindowDataset:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown data split: {split}")
    name = str(model_name)
    if name not in SUPPLEMENTAL_MODEL_NAMES:
        raise ValueError(f"Unknown supplemental model: {name}")
    uses_rr = name in {"multiscale_cnn_rr", "rr_only"}
    include_waveform = name != "rr_only"
    return MITBIHWindowDataset(
        context["index_path"],
        context["signal_dir"],
        split,
        window_seconds,
        context["base_config"]["data"]["mitbih"]["sampling_rate"],
        include_classes=context["primary_classes"],
        rr_feature_csv=rr_feature_path(context, split) if uses_rr else None,
        include_waveform=include_waveform,
    )


def build_supplemental_loader(
    dataset,
    base_config: dict,
    batch_size: int | None = None,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    training = base_config["training"]
    batch = int(batch_size or training.get("micro_batch_size", 32))
    if batch < 1:
        raise ValueError("Supplemental batch size must be positive.")
    if shuffle:
        sampler = EpochCappedSampler(
            dataset,
            normal_cap=int(base_config["data"]["mitbih"].get("epoch_cap_n", 20000)),
            seed=int(seed),
        )
        return DataLoader(
            dataset,
            batch_size=batch,
            sampler=sampler,
            num_workers=int(training.get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
        )
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def build_supplemental_model_for_context(
    context: dict[str, Any],
    model_name: str,
):
    model_config = dict(context["base_config"])
    model_config["model"] = dict(context["base_config"]["model"])
    supplemental_model_config = context.get("supplemental_config", {}).get("model")
    if supplemental_model_config is not None:
        model_config["model"]["supplemental"] = dict(supplemental_model_config)
    return build_supplemental_model(
        model_name,
        model_config,
        input_channels=1,
        num_classes=len(context["primary_classes"]),
    )


def supplemental_capacity_inventory(context: dict[str, Any]) -> dict[str, dict]:
    inventory = {}
    for name in context["models"]:
        model = build_supplemental_model_for_context(context, name)
        parameters = list(model.parameters())
        trainable = [parameter for parameter in parameters if parameter.requires_grad]
        total = int(sum(parameter.numel() for parameter in parameters))
        trainable_total = int(sum(parameter.numel() for parameter in trainable))
        if trainable_total <= 0 or total < trainable_total:
            raise RuntimeError(f"Invalid parameter inventory for {name}.")
        inventory[name] = {
            "model_name": str(model.model_name),
            "architecture": type(model).__name__,
            "trainable_parameters": trainable_total,
            "registered_parameters": total,
            "trainable_parameter_tensors": len(trainable),
            "registered_parameter_tensors": len(parameters),
            "uses_waveform": name != "rr_only",
            "uses_rr_features": name != "multiscale_cnn",
            "context_behavior": (
                "context_invariant"
                if name in context.get("context_independent_models", ())
                else "context_dependent"
            ),
            "num_classes": len(context["primary_classes"]),
            "class_names": list(context["primary_classes"]),
        }
    return inventory


def balanced_indices(labels, samples_per_class: int = 16, seed: int = 0) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Balanced subset requires one dimensional non empty labels.")
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive.")
    rng = np.random.default_rng(int(seed))
    chosen = []
    for class_id in range(len(AAMI_MACRO_CLASSES)):
        indices = np.flatnonzero(labels == class_id)
        if indices.size < samples_per_class:
            raise ValueError(
                f"Class {AAMI_MACRO_CLASSES[class_id]} has {indices.size} examples, "
                f"but {samples_per_class} are required."
            )
        chosen.extend(
            rng.choice(indices, size=samples_per_class, replace=False).tolist()
        )
    return np.asarray(sorted(chosen), dtype=np.int64)


def gate_report_path(context: dict[str, Any], gate_name: str) -> Path:
    allowed = {"G2_capacity", "G3_overfit", "G4_compute", "G4_approval"}
    if gate_name not in allowed:
        raise ValueError(f"Unknown supplemental gate {gate_name!r}.")
    return context["gate_directory"] / f"supplemental_{gate_name}.json"


def write_supplemental_gate(context: dict[str, Any], gate_name: str, report: dict) -> Path:
    path = gate_report_path(context, gate_name)
    complete = {
        **report,
        "gate": gate_name,
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "protocol": context["protocol"],
    }
    write_json_atomic(path, complete)
    return path


def read_supplemental_gate(
    context: dict[str, Any],
    gate_name: str,
    expected_status: str = "PASS",
) -> dict:
    path = gate_report_path(context, gate_name)
    if not path.is_file():
        raise FileNotFoundError(f"Supplemental gate {gate_name} is missing: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "gate": gate_name,
        "status": expected_status,
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "protocol": context["protocol"],
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise RuntimeError(
                f"Supplemental gate {gate_name} has invalid {key}: "
                f"{report.get(key)!r}, expected {value!r}."
            )
    return report


def supplemental_metadata_digest(context: dict[str, Any]) -> str:
    """Hash the exact persisted RR feature metadata file used by this run."""
    path = Path(context["rr_metadata_path"])
    if not path.is_file():
        raise FileNotFoundError(f"RR feature metadata is missing: {path}")
    return sha256_file(path)


def validate_supplemental_learning_rate_payload(
    context: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, float]:
    """Validate validation-selected LR evidence for the exact supplemental study."""
    if not isinstance(payload, dict):
        raise ValueError("Supplemental learning rate artifact must be a mapping.")
    expected_fields = {
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "selection_window_seconds": float(
            context["supplemental_config"]["learning_rate_selection_window_seconds"]
        ),
        "selection_seed": int(
            context["supplemental_config"]["learning_rate_selection_seed"]
        ),
    }
    for key, expected in expected_fields.items():
        if payload.get(key) != expected:
            raise RuntimeError(
                f"Supplemental learning rate artifact has stale or mismatched {key}: "
                f"{payload.get(key)!r}, expected {expected!r}."
            )
    expected_grid = [float(value) for value in context["learning_rate_grid"]]
    observed_grid = payload.get("learning_rate_grid")
    if not isinstance(observed_grid, list) or [
        float(value) for value in observed_grid
    ] != expected_grid:
        raise RuntimeError("Supplemental learning rate artifact has a stale learning rate grid.")
    expected_contexts = {
        name: list(supplemental_context_keys(context, name))
        for name in context["models"]
    }
    if payload.get("contexts_by_model") != expected_contexts:
        raise RuntimeError("Supplemental learning rate artifact has stale context metadata.")
    expected_loader_windows = {
        name: float(context["supplemental_config"]["learning_rate_selection_window_seconds"])
        for name in context["models"]
    }
    observed_loader_windows = payload.get("selection_loader_window_seconds")
    if observed_loader_windows != expected_loader_windows:
        raise RuntimeError(
            "Supplemental learning rate artifact has stale loader reference windows."
        )
    if payload.get("validation_only") is not True or payload.get("test_records_touched") is not False:
        raise RuntimeError("Supplemental learning rate selection must use validation only and never touch test data.")
    models = payload.get("models")
    if not isinstance(models, dict) or set(models) != set(context["models"]):
        raise ValueError("Supplemental learning rate artifact must contain exactly all three models.")

    selected = {}
    grid = tuple(float(value) for value in context["learning_rate_grid"])
    for name in context["models"]:
        result = models[name]
        if not isinstance(result, dict):
            raise ValueError(f"Supplemental learning rate result for {name} is invalid.")
        rate = float(result.get("learning_rate", float("nan")))
        if not np.isfinite(rate) or rate not in grid:
            raise ValueError(f"Supplemental learning rate for {name} is outside the registered grid.")
        trials = result.get("trials")
        if not isinstance(trials, list) or len(trials) != len(grid):
            raise ValueError(f"Supplemental learning rate trials are incomplete for {name}.")
        observed_rates = [float(trial.get("learning_rate", float("nan"))) for trial in trials]
        if sorted(observed_rates) != sorted(grid):
            raise ValueError(f"Supplemental learning rate trials do not match the registered grid for {name}.")
        scores = [float(trial.get("best_validation_macro_f1", float("nan"))) for trial in trials]
        if not np.isfinite(np.asarray(scores, dtype=np.float64)).all():
            raise ValueError(f"Supplemental validation scores are non finite for {name}.")
        best_score = max(scores)
        best_rates = [
            float(trial["learning_rate"])
            for trial in trials
            if float(trial["best_validation_macro_f1"]) == best_score
        ]
        expected_rate = min(best_rates)
        if rate != expected_rate:
            raise ValueError(
                f"Supplemental selected learning rate for {name} does not follow the "
                "highest validation macro F1 and lower learning rate tie break."
            )
        selected[name] = rate
    return selected

