import numpy as np
import pytest

from ecgstudy.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    balanced_indices,
    supplemental_capacity_inventory,
)


def test_supplemental_config_keeps_separate_three_model_matrix():
    assert SUPPLEMENTAL_MODEL_NAMES == (
        "multiscale_cnn",
        "multiscale_cnn_rr",
        "rr_only",
    )


def test_balanced_indices_selects_exact_primary_class_counts():
    labels = np.repeat(np.arange(4), 40)
    indices = balanced_indices(labels, samples_per_class=16, seed=44)
    assert indices.shape == (64,)
    counts = np.bincount(labels[indices], minlength=4)
    np.testing.assert_array_equal(counts, np.asarray([16, 16, 16, 16]))
    np.testing.assert_array_equal(
        indices, balanced_indices(labels, samples_per_class=16, seed=44)
    )


def test_balanced_indices_rejects_insufficient_class_support():
    labels = np.asarray([0] * 16 + [1] * 16 + [2] * 16 + [3] * 15)
    with pytest.raises(ValueError, match="Class F has 15"):
        balanced_indices(labels, samples_per_class=16, seed=1)


def test_supplemental_capacity_inventory_is_separate_and_reports_input_modes():
    context = {
        "models": SUPPLEMENTAL_MODEL_NAMES,
        "base_config": {
            "model": {
                "d_model": 32,
                "patch_size": 8,
                "dropout": 0.0,
                "supplemental": {
                    "d_model": 32,
                    "patch_size": 8,
                    "dropout": 0.0,
                    "branch_channels": 8,
                    "kernels": [7, 15, 31],
                    "residual_layers": 1,
                },
            }
        },
        "primary_classes": ("N", "S", "V", "F"),
    }
    inventory = supplemental_capacity_inventory(context)
    assert set(inventory) == set(SUPPLEMENTAL_MODEL_NAMES)
    assert inventory["multiscale_cnn"]["uses_waveform"] is True
    assert inventory["multiscale_cnn"]["uses_rr_features"] is False
    assert inventory["multiscale_cnn_rr"]["uses_waveform"] is True
    assert inventory["multiscale_cnn_rr"]["uses_rr_features"] is True
    assert inventory["rr_only"]["uses_waveform"] is False
    assert inventory["rr_only"]["uses_rr_features"] is True
    assert all(row["trainable_parameters"] > 0 for row in inventory.values())
    assert all(row["num_classes"] == 4 for row in inventory.values())
