from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scripts.profile_supplemental import count_conv_linear_macs
from scripts.analyze_supplemental import (
    _load_predictions,
    validate_identity_matrix,
    validate_profile_artifacts,
)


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


def test_identity_matrix_checks_all_windows_as_well_as_models():
    models = ("multiscale_cnn", "multiscale_cnn_rr", "rr_only")
    windows = (0.8, 3.0)
    base = {
        "y_true": np.asarray([0, 1]),
        "records": np.asarray([100, 100]),
        "samples": np.asarray([10, 20]),
        "subject_groups": np.asarray(["subject_100", "subject_100"]),
    }
    refs = {
        (model, window): {key: value.copy() for key, value in base.items()}
        for model in models for window in windows
    }
    validate_identity_matrix(refs, models, windows)
    refs[("rr_only", 3.0)]["samples"][0] = 11
    with pytest.raises(ValueError, match="model or context"):
        validate_identity_matrix(refs, models, windows)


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
    }
    rows = []
    for model in context["models"]:
        for window in context["windows_seconds"]:
            for batch in (1, 32):
                rows.append({
                    "model": model,
                    "window_s": window,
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
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "mac_counter": "torch forward hooks on Conv1d and Linear modules",
        "mac_operator_scope": "Conv1d and Linear only.",
        "hardware": {"gpu": "Test GPU"},
    }
    json_path.write_text(json.dumps(metadata), encoding="utf-8")
    result = validate_profile_artifacts(csv_path, json_path, context)
    assert len(result) == 12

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
