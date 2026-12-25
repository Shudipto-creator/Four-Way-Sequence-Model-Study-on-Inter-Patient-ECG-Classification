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
        "context_independent_models": ("rr_only",),
    }
    inventory = supplemental_capacity_inventory(context)
    assert set(inventory) == set(SUPPLEMENTAL_MODEL_NAMES)
    assert inventory["multiscale_cnn"]["uses_waveform"] is True
    assert inventory["multiscale_cnn"]["uses_rr_features"] is False
    assert inventory["multiscale_cnn_rr"]["uses_waveform"] is True
    assert inventory["multiscale_cnn_rr"]["uses_rr_features"] is True
    assert inventory["rr_only"]["uses_waveform"] is False
    assert inventory["rr_only"]["uses_rr_features"] is True
    assert inventory["multiscale_cnn"]["context_behavior"] == "context_dependent"
    assert inventory["multiscale_cnn_rr"]["context_behavior"] == "context_dependent"
    assert inventory["rr_only"]["context_behavior"] == "context_invariant"
    assert all(row["trainable_parameters"] > 0 for row in inventory.values())
    assert all(row["num_classes"] == 4 for row in inventory.values())


def _supplemental_context_for_lr_tests():
    return {
        "git_commit": "test_commit",
        "base_config_sha256": "base_hash",
        "supplemental_config_sha256": "supp_hash",
        "supplemental_config": {
            "learning_rate_selection_window_seconds": 3.0,
            "learning_rate_selection_seed": 0,
            "windows_seconds": (0.8, 3.0, 6.0, 12.0),
            "context_independent_models": ("rr_only",),
        },
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "context_independent_models": ("rr_only",),
        "learning_rate_grid": (0.001, 0.0005, 0.0002),
        "models": ("multiscale_cnn", "multiscale_cnn_rr", "rr_only"),
    }


def _valid_lr_payload():
    return {
        "git_commit": "test_commit",
        "base_config_sha256": "base_hash",
        "supplemental_config_sha256": "supp_hash",
        "selection_window_seconds": 3.0,
        "selection_seed": 0,
        "learning_rate_grid": [0.001, 0.0005, 0.0002],
        "validation_only": True,
        "test_records_touched": False,
        "contexts_by_model": {
            "multiscale_cnn": ["0.8", "3", "6", "12"],
            "multiscale_cnn_rr": ["0.8", "3", "6", "12"],
            "rr_only": ["context_independent"],
        },
        "selection_loader_window_seconds": {
            "multiscale_cnn": 3.0,
            "multiscale_cnn_rr": 3.0,
            "rr_only": 3.0,
        },
        "models": {
            name: {
                "learning_rate": 0.0005,
                "trials": [
                    {"learning_rate": 0.001, "best_validation_macro_f1": 0.70},
                    {"learning_rate": 0.0005, "best_validation_macro_f1": 0.80},
                    {"learning_rate": 0.0002, "best_validation_macro_f1": 0.75},
                ],
            }
            for name in ("multiscale_cnn", "multiscale_cnn_rr", "rr_only")
        },
    }


def test_supplemental_learning_rate_payload_requires_exact_revision_and_model_set():
    from ecgstudy.supplemental import validate_supplemental_learning_rate_payload

    context = _supplemental_context_for_lr_tests()
    payload = _valid_lr_payload()
    selected = validate_supplemental_learning_rate_payload(context, payload)
    assert selected == {
        "multiscale_cnn": 0.0005,
        "multiscale_cnn_rr": 0.0005,
        "rr_only": 0.0005,
    }

    stale = dict(payload)
    stale["git_commit"] = "stale_commit"
    with pytest.raises(RuntimeError, match="git_commit"):
        validate_supplemental_learning_rate_payload(context, stale)

    incomplete = dict(payload)
    incomplete["models"] = {"multiscale_cnn": payload["models"]["multiscale_cnn"]}
    with pytest.raises(ValueError, match="exactly all three models"):
        validate_supplemental_learning_rate_payload(context, incomplete)


def test_supplemental_learning_rate_payload_enforces_lower_rate_tie_break():
    from ecgstudy.supplemental import validate_supplemental_learning_rate_payload

    context = _supplemental_context_for_lr_tests()
    payload = _valid_lr_payload()
    payload["models"]["rr_only"]["trials"][0]["best_validation_macro_f1"] = 0.80
    payload["models"]["rr_only"]["learning_rate"] = 0.001
    with pytest.raises(ValueError, match="lower learning rate"):
        validate_supplemental_learning_rate_payload(context, payload)


def test_supplemental_model_architecture_is_loaded_from_supplemental_config():
    from ecgstudy.supplemental import build_supplemental_model_for_context

    context = {
        "models": SUPPLEMENTAL_MODEL_NAMES,
        "primary_classes": ("N", "S", "V", "F"),
        "base_config": {
            "model": {
                "d_model": 128,
                "patch_size": 8,
                "dropout": 0.1,
            }
        },
        "supplemental_config": {
            "model": {
                "d_model": 64,
                "patch_size": 16,
                "dropout": 0.2,
                "branch_channels": 16,
                "kernels": [5, 11, 21],
                "residual_layers": 3,
            }
        },
    }
    model = build_supplemental_model_for_context(context, "multiscale_cnn")
    assert model.encoder.patch_size == 16
    assert model.encoder.branch_kernels == (5, 11, 21)
    assert model.encoder.output_norm.normalized_shape == (64,)


def test_rr_only_is_context_independent_but_waveform_models_keep_all_contexts():
    from ecgstudy.supplemental import (
        supplemental_context_keys,
        supplemental_reference_window,
    )

    context = {
        "models": SUPPLEMENTAL_MODEL_NAMES,
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "context_independent_models": ("rr_only",),
        "context_independent_reference_window_seconds": 3.0,
    }
    assert supplemental_context_keys(context, "multiscale_cnn") == (
        "0.8", "3", "6", "12"
    )
    assert supplemental_context_keys(context, "multiscale_cnn_rr") == (
        "0.8", "3", "6", "12"
    )
    assert supplemental_context_keys(context, "rr_only") == ("context_independent",)
    assert supplemental_reference_window(context, "rr_only", "context_independent") == 3.0
    assert supplemental_reference_window(context, "multiscale_cnn", "0.8") == 0.8


def test_supplemental_context_rejects_claiming_waveform_models_are_context_independent():
    from ecgstudy.supplemental import supplemental_context_keys

    context = {
        "models": SUPPLEMENTAL_MODEL_NAMES,
        "windows_seconds": (0.8, 3.0, 6.0, 12.0),
        "context_independent_models": ("multiscale_cnn",),
        "context_independent_reference_window_seconds": 3.0,
    }
    with pytest.raises(ValueError, match="Unknown supplemental model") as error:
        supplemental_context_keys(context, "unknown")
    assert "unknown" in str(error.value)


def test_supplemental_learning_rate_payload_rejects_wrong_rr_loader_reference():
    from ecgstudy.supplemental import validate_supplemental_learning_rate_payload

    context = _supplemental_context_for_lr_tests()
    payload = _valid_lr_payload()
    payload["selection_loader_window_seconds"] = {
        "multiscale_cnn": 3.0,
        "multiscale_cnn_rr": 3.0,
        "rr_only": 6.0,
    }
    with pytest.raises(RuntimeError, match="loader reference windows"):
        validate_supplemental_learning_rate_payload(context, payload)


def test_supplemental_learning_rate_payload_rejects_stale_context_map():
    from ecgstudy.supplemental import validate_supplemental_learning_rate_payload

    context = _supplemental_context_for_lr_tests()
    payload = _valid_lr_payload()
    payload["contexts_by_model"]["rr_only"] = ["3", "6"]
    with pytest.raises(RuntimeError, match="stale context metadata"):
        validate_supplemental_learning_rate_payload(context, payload)


def test_supplemental_learning_rate_payload_rejects_stale_grid():
    from ecgstudy.supplemental import validate_supplemental_learning_rate_payload

    context = _supplemental_context_for_lr_tests()
    payload = _valid_lr_payload()
    payload["learning_rate_grid"] = [0.01, 0.005, 0.002]
    with pytest.raises(RuntimeError, match="stale learning rate grid"):
        validate_supplemental_learning_rate_payload(context, payload)
