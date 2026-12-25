from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import importlib.util

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PROFILE = _load_script("profile_supplemental")
_ANALYSIS = _load_script("analyze_supplemental")
count_conv_linear_macs = _PROFILE.count_conv_linear_macs
MAC_OPERATOR_SCOPE = _PROFILE.MAC_OPERATOR_SCOPE
_load_predictions = _ANALYSIS._load_predictions
prediction_context_key = _ANALYSIS.prediction_context_key
validate_identity_matrix = _ANALYSIS.validate_identity_matrix
validate_profile_artifacts = _ANALYSIS.validate_profile_artifacts


def test_conv_linear_macs_count_known_layers_exactly():
    model = nn.Sequential(
        nn.Conv1d(2, 4, kernel_size=3, padding=1, bias=True),
        nn.Flatten(),
        nn.Linear(4 * 5, 3, bias=True),
    )
    waveform = torch.randn(2, 2, 5)
    report = count_conv_linear_macs(model, waveform)
    expected_conv = 2 * 4 * 5 * 2 * 3
    expected_linear = 2 * 3 * (4 * 5)
    assert report["macs_per_batch"] == expected_conv + expected_linear
    assert report["macs_per_example"] == pytest.approx(
        (expected_conv + expected_linear) / 2
    )
    assert "Conv1d and Linear" in report["operator_scope"]


def test_load_predictions_rejects_non_normalized_probabilities_and_empty_groups(tmp_path):
    path = tmp_path / "preds.npz"
    np.savez_compressed(
        path,
        y_true=np.asarray([0, 1]),
        y_pred=np.asarray([0, 1]),
        probabilities=np.asarray([[0.8, 0.8, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        records=np.asarray([100, 100]),
        samples=np.asarray([10, 20]),
        subject_groups=np.asarray(["subject_100", ""]),
    )
    with pytest.raises(ValueError, match="sum to one"):
        _load_predictions(path)


def test_identity_matrix_checks_all_waveform_contexts_and_one_rr_only_archive():
    models = ("multiscale_cnn", "multiscale_cnn_rr", "rr_only")
    context = {
        "models": models,
        "windows_seconds": (0.8, 3.0),
        "context_independent_models": ("rr_only",),
    }
    base = {
        "y_true": np.asarray([0, 1]),
        "records": np.asarray([100, 100]),
        "samples": np.asarray([10, 20]),
        "subject_groups": np.asarray(["subject_100", "subject_100"]),
    }
    refs = {
        (model, context_key): {key: value.copy() for key, value in base.items()}
        for model in ("multiscale_cnn", "multiscale_cnn_rr")
        for context_key in ("0.8", "3")
    }
    refs[("rr_only", "context_independent")] = {
        key: value.copy() for key, value in base.items()
    }
    validate_identity_matrix(refs, context)
    refs[("rr_only", "context_independent")]["samples"][0] = 11
    with pytest.raises(ValueError, match="model or context"):
        validate_identity_matrix(refs, context)


def test_rr_only_prediction_context_key_is_reused_not_retrained():
    context = {
        "context_independent_models": ("rr_only",),
    }
    assert prediction_context_key(context, "rr_only", 0.8) == "context_independent"
    assert prediction_context_key(context, "rr_only", 12.0) == "context_independent"
    assert prediction_context_key(context, "multiscale_cnn", 0.8) == "0.8"
    assert prediction_context_key(context, "multiscale_cnn_rr", 12.0) == "12"


def test_profile_artifacts_require_exact_revision_hash_and_all_cells(tmp_path):
    csv_path = tmp_path / "inference.csv"
    json_path = tmp_path / "inference.json"
    context = {
        "git_commit": "current",
        "base_config_sha256": "base",
        "supplemental_config_sha256": "supp",
        "seeds": (0, 1, 2, 3, 4),
        "models": ("multiscale_cnn", "multiscale_cnn_rr", "rr_only"),
        "windows_seconds": (0.8, 3.0),
        "context_independent_models": ("rr_only",),
        "context_independent_reference_window_seconds": 3.0,
    }
    contexts_by_model = {
        model: (("context_independent",) if model == "rr_only" else ("0.8", "3"))
        for model in context["models"]
    }
    rows = []
    for model in context["models"]:
        for context_key in contexts_by_model[model]:
            reference_window = 3.0 if context_key == "context_independent" else float(context_key)
            for batch in (1, 32):
                rows.append({
                    "model": model,
                    "window_s": context_key,
                    "context_behavior": (
                        "context_invariant"
                        if context_key == "context_independent"
                        else "context_dependent"
                    ),
                    "reference_window_s": reference_window,
                    "batch_size": batch,
                    "seed": 0,
                    "latency_ms_median": 1.5,
                    "latency_ms_iqr": 0.2,
                    "peak_allocated_mb": 100.0,
                    "macs_per_batch": 1000,
                    "macs_per_example": 1000 / batch,
                    "parameters": 2000,
                    "git_commit": "current",
                    "timestamp": "now",
                    "mac_operator_scope": "Conv1d and Linear only.",
                    "data_split": "validation",
                })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    import hashlib

    metadata = {
        "git_commit": "current",
        "base_config_sha256": "base",
        "supplemental_config_sha256": "supp",
        "data_split": "validation",
        "seed": 0,
        "rows": len(rows),
        "contexts_by_model": contexts_by_model,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "mac_counter": "torch forward hooks on Conv1d and Linear modules",
        "mac_operator_scope": "Conv1d and Linear only.",
        "hardware": {"gpu": "Test GPU"},
    }
    json_path.write_text(json.dumps(metadata), encoding="utf-8")
    result = validate_profile_artifacts(csv_path, json_path, context)
    assert len(result) == 10

    metadata["csv_sha256"] = "wrong"
    json_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="CSV hash"):
        validate_profile_artifacts(csv_path, json_path, context)


def test_load_predictions_rejects_empty_subject_identity(tmp_path):
    path = tmp_path / "preds.npz"
    np.savez_compressed(
        path,
        y_true=np.asarray([0, 1]),
        y_pred=np.asarray([0, 1]),
        probabilities=np.asarray([[0.9, 0.03, 0.03, 0.04], [0.02, 0.92, 0.03, 0.03]]),
        records=np.asarray([100, 100]),
        samples=np.asarray([10, 20]),
        subject_groups=np.asarray(["subject_100", ""]),
    )
    with pytest.raises(ValueError, match="blank"):
        _load_predictions(path)


def test_profile_csv_and_json_share_one_mac_operator_scope():
    assert "Conv1d and Linear" in MAC_OPERATOR_SCOPE
    assert "normalization" in MAC_OPERATOR_SCOPE
    assert "unsupported operators" in MAC_OPERATOR_SCOPE
