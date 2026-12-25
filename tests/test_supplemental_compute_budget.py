from __future__ import annotations

import numpy as np
import pytest

import importlib.util
from pathlib import Path

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "approve_supplemental_compute.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "approve_supplemental_compute", _SCRIPT_PATH
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load supplemental compute approval from {_SCRIPT_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
calculate_supplemental_upper_bounds = _MODULE.calculate_supplemental_upper_bounds


def test_supplemental_compute_budget_counts_rr_only_once():
    contexts = {
        "multiscale_cnn": ("0.8", "3", "6", "12"),
        "multiscale_cnn_rr": ("0.8", "3", "6", "12"),
        "rr_only": ("context_independent",),
    }
    cells = {}
    for model, keys in contexts.items():
        cells[model] = {}
        for key in keys:
            cells[model][key] = {
                "status": "completed",
                "epoch_time_s": 10.0,
                "peak_allocated_mb": 1000.0,
            }
    report = {
        "models": list(contexts),
        "contexts_by_model": contexts,
        "learning_rate_selection_key_by_model": {
            "multiscale_cnn": "3",
            "multiscale_cnn_rr": "3",
            "rr_only": "context_independent",
        },
        "window_measurements": cells,
    }
    result = calculate_supplemental_upper_bounds(
        report, max_epochs=100, seed_count=5, lr_count=3
    )
    assert len(result["per_model_window_seconds"]) == 9
    assert result["main_matrix_seconds_upper_bound"] == 9 * 10 * 100 * 5
    assert result["learning_rate_selection_seconds_upper_bound"] == 3 * 10 * 100 * 3


def test_supplemental_compute_budget_rejects_missing_context_cell():
    report = {
        "models": ["rr_only"],
        "contexts_by_model": {"rr_only": ["context_independent"]},
        "learning_rate_selection_key_by_model": {"rr_only": "context_independent"},
        "window_measurements": {"rr_only": {}},
    }
    with pytest.raises(ValueError, match="do not match"):
        calculate_supplemental_upper_bounds(
            report, max_epochs=100, seed_count=5, lr_count=3
        )


def test_compute_budget_requires_all_45_unique_fitted_conditions():
    contexts = {
        "multiscale_cnn": ["0.8", "3", "6", "12"],
        "multiscale_cnn_rr": ["0.8", "3", "6", "12"],
        "rr_only": ["context_independent"],
    }
    assert sum(len(values) for values in contexts.values()) == 9

    cells = {
        model: {
            key: {
                "status": "completed",
                "epoch_time_s": 10.0,
                "peak_allocated_mb": 500.0,
            }
            for key in keys
        }
        for model, keys in contexts.items()
    }
    report = {
        "models": list(contexts),
        "contexts_by_model": contexts,
        "learning_rate_selection_key_by_model": {
            "multiscale_cnn": "3",
            "multiscale_cnn_rr": "3",
            "rr_only": "context_independent",
        },
        "window_measurements": cells,
    }
    result = calculate_supplemental_upper_bounds(
        report, max_epochs=10, seed_count=5, lr_count=3
    )
    assert result["unique_fitted_condition_count"] == 9
    assert result["main_matrix_seconds_upper_bound"] == 9 * 10 * 10 * 5


def test_supplemental_compute_budget_rejects_wrong_rr_only_context_key():
    contexts = {
        "multiscale_cnn": ("0.8", "3", "6", "12"),
        "multiscale_cnn_rr": ("0.8", "3", "6", "12"),
        "rr_only": ("3",),
    }
    measurements = {
        model: {
            key: {
                "status": "completed",
                "epoch_time_s": 10.0,
                "peak_allocated_mb": 500.0,
            }
            for key in keys
        }
        for model, keys in contexts.items()
    }
    report = {
        "models": list(contexts),
        "contexts_by_model": contexts,
        "learning_rate_selection_key_by_model": {
            "multiscale_cnn": "3",
            "multiscale_cnn_rr": "3",
            "rr_only": "3",
        },
        "window_measurements": measurements,
    }
    with pytest.raises(ValueError, match="model contexts"):
        calculate_supplemental_upper_bounds(
            report, max_epochs=60, seed_count=5, lr_count=3
        )
