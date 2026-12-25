from __future__ import annotations

import numpy as np
import pytest

from scripts.approve_supplemental_compute import calculate_supplemental_upper_bounds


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
