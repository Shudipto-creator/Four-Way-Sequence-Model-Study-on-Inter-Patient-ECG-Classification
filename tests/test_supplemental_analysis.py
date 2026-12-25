import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_supplemental.py"
_SPEC = importlib.util.spec_from_file_location("analyze_supplemental", _SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load supplemental analysis from {_SCRIPT_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_compare_seeded_runs = _MODULE._compare_seeded_runs
_primary_run_id = _MODULE._primary_run_id
_supplemental_run_id = _MODULE._supplemental_run_id


def make_prediction_bundle(y_true, records, samples, groups, y_pred=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    return {
        "y_true": y_true,
        "y_pred": (
            np.asarray(y_pred, dtype=np.int64)
            if y_pred is not None
            else y_true.copy()
        ),
        "records": np.asarray(records, dtype=np.int64),
        "samples": np.asarray(samples, dtype=np.int64),
        "subject_groups": np.asarray(groups, dtype=str),
    }


def make_paired_seed_predictions():
    y_true = np.tile(np.asarray([0, 1, 2, 3], dtype=np.int64), 5)
    records = np.repeat(np.asarray([100, 101, 103, 105, 106]), 4)
    samples = np.tile(np.asarray([100, 200, 300, 400]), 5)
    groups = np.repeat(
        np.asarray(["p100", "p101", "p103", "p105", "p106"]), 4
    )
    model_a = {}
    model_b = {}
    for seed in range(5):
        model_a[seed] = make_prediction_bundle(
            y_true, records, samples, groups, y_true
        )
        prediction = y_true.copy()
        if seed % 2 == 0:
            prediction[::5] = (prediction[::5] + 1) % 4
        model_b[seed] = make_prediction_bundle(
            y_true, records, samples, groups, prediction
        )
    return model_a, model_b


def test_crossed_supplemental_comparison_returns_paired_patient_and_seed_interval():
    model_a, model_b = make_paired_seed_predictions()
    result = _compare_seeded_runs(
        model_a,
        model_b,
        (0, 1, 2, 3, 4),
        context="CNN versus Transformer at 3s",
        n_resamples=1000,
        confidence=0.95,
        bootstrap_seed=91,
    )
    assert result["n_seeds"] == 5
    assert result["seed_ids"] == "0,1,2,3,4"
    assert result["n_groups"] == 5
    assert result["test_beats"] == 20
    assert result["ci_low"] <= result["ci_high"]
    assert result["interval_type"] == (
        "paired crossed patient and training-seed percentile bootstrap"
    )
    assert set(result["class_subject_support"]) == {"0", "1", "2", "3"}
    assert set(result["bootstrap_absent_class_fraction"]) == {"0", "1", "2", "3"}


def test_crossed_supplemental_comparison_rejects_missing_training_seed():
    model_a, model_b = make_paired_seed_predictions()
    model_b.pop(4)
    with pytest.raises(ValueError, match="incomplete training seed set"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=92,
        )


def test_crossed_supplemental_comparison_rejects_shifted_sample_identity():
    model_a, model_b = make_paired_seed_predictions()
    model_b[2]["samples"] = model_b[2]["samples"].copy()
    model_b[2]["samples"][0] += 1
    with pytest.raises(ValueError, match="not aligned|maps to multiple subjects"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=93,
        )


def test_crossed_supplemental_comparison_rejects_changed_patient_identity():
    model_a, model_b = make_paired_seed_predictions()
    model_b[1]["subject_groups"] = model_b[1]["subject_groups"].copy()
    model_b[1]["subject_groups"][0] = "different_patient"
    with pytest.raises(ValueError, match="not aligned|maps to multiple subjects"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=94,
        )


def test_crossed_supplemental_comparison_rejects_different_true_labels():
    model_a, model_b = make_paired_seed_predictions()
    model_b[3]["y_true"] = model_b[3]["y_true"].copy()
    model_b[3]["y_true"][0] = (model_b[3]["y_true"][0] + 1) % 4
    with pytest.raises(ValueError, match="not aligned|True labels differ"):
        _compare_seeded_runs(
            model_a,
            model_b,
            (0, 1, 2, 3, 4),
            context="CNN versus Transformer",
            n_resamples=1000,
            confidence=0.95,
            bootstrap_seed=95,
        )


def test_supplemental_run_identifiers_keep_rr_only_context_independent():
    assert _primary_run_id("bilstm", 3.0, 4, "strict_subject") == (
        "mitbih_bilstm_3s_seed4_strict_subject_full"
    )
    assert _supplemental_run_id(
        "multiscale_cnn", 0.8, 2, "strict_subject"
    ) == "supplemental_multiscale_cnn_0.8s_seed2_strict_subject"
    assert _supplemental_run_id(
        "rr_only", 3.0, 2, "strict_subject"
    ) == "supplemental_rr_only_context_independent_seed2_strict_subject"
