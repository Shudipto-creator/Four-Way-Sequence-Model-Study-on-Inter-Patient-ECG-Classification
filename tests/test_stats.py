import numpy as np
import pytest
from ecgstudy.stats import (
    bootstrap_metric_by_group, cluster_bootstrap_paired_macro_f1,
    cluster_bootstrap_seed_averaged_metric,
    cluster_bootstrap_seed_averaged_paired_accuracy,
    cluster_bootstrap_seed_averaged_paired_macro_f1, fit_loglog_slope,
)

def test_patient_cluster_bootstrap_returns_finite_interval():
    # Every cluster contains every class, so cluster resampling cannot remove
    # a class from a replicate. A perfect classifier must have a point and CI of 1.
    y = np.tile(np.asarray([0, 1, 2, 3]), 4)
    groups = np.repeat(np.asarray(["a", "b", "c", "d"]), 4)
    result = bootstrap_metric_by_group(y, y, groups, n_resamples=100, seed=3)
    assert result["n_groups"] == 4
    assert result["estimate"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)

def test_paired_bootstrap_uses_the_same_resampled_groups():
    y = np.asarray([0, 1, 0, 1, 2, 3, 0, 2])
    p = np.asarray([0, 1, 1, 1, 2, 3, 0, 2])
    result = cluster_bootstrap_paired_macro_f1(
        y, p, p, np.asarray(["a", "a", "b", "b", "c", "c", "d", "d"]),
        n_resamples=100, seed=2,
    )
    assert result["difference"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)

def test_loglog_slope_recovers_quadratic_scaling():
    x = np.asarray([2, 4, 8, 16], dtype=float)
    result = fit_loglog_slope(x, x**2)
    assert result["slope"] == pytest.approx(2.0)
    assert result["r_squared"] == pytest.approx(1.0)

def test_loglog_slope_rejects_insufficient_values():
    with pytest.raises(ValueError):
        fit_loglog_slope([1], [2])


def test_seed_averaged_cluster_bootstrap_pairs_same_patients_and_seeds():
    y = np.tile(np.asarray([0, 1, 2, 3]), 3)
    groups = np.repeat(np.asarray(["a", "b", "c"]), 4)
    prediction_a = {0: y.copy(), 1: y.copy()}
    prediction_b = {0: y.copy(), 1: y.copy()}
    result = cluster_bootstrap_seed_averaged_paired_macro_f1(
        y, prediction_a, prediction_b, groups, n_resamples=100, seed=7,
    )
    assert result["n_groups"] == 3
    assert result["n_seeds"] == 2
    assert result["estimate_a"] == pytest.approx(1.0)
    assert result["estimate_b"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)


def test_seed_averaged_metric_bootstraps_patients_not_beats():
    y = np.tile(np.asarray([0, 1, 2, 3]), 3)
    groups = np.repeat(np.asarray(["a", "b", "c"]), 4)
    predictions = {0: y.copy(), 1: y.copy()}
    result = cluster_bootstrap_seed_averaged_metric(
        y, predictions, groups, n_resamples=100, seed=5,
    )
    assert result["estimate"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)
    assert result["n_groups"] == 3
    assert result["n_seeds"] == 2


def test_seed_averaged_paired_accuracy_bootstrap_uses_identical_subjects():
    y = np.tile(np.asarray([0, 1]), 4)
    groups = np.repeat(np.asarray(["a", "b", "c", "d"]), 2)
    good = {0: y.copy(), 1: y.copy()}
    bad = {0: np.zeros_like(y), 1: np.zeros_like(y)}
    result = cluster_bootstrap_seed_averaged_paired_accuracy(
        y, good, bad, groups, n_resamples=100, seed=3,
    )
    assert result["estimate_a"] == pytest.approx(1.0)
    assert result["estimate_b"] == pytest.approx(0.5)
    assert result["difference"] == pytest.approx(0.5)
    assert result["n_groups"] == 4
    assert result["n_seeds"] == 2

from ecgstudy.stats import cluster_seed_bootstrap_paired_macro_f1


def test_crossed_patient_seed_bootstrap_is_paired_and_reports_support():
    y = np.tile(np.asarray([0, 1, 2, 3]), 4)
    groups = np.repeat(np.asarray(["a", "b", "c", "d"]), 4)
    pred_a = {0: y.copy(), 1: y.copy(), 2: y.copy()}
    pred_b = {0: y.copy(), 1: y.copy(), 2: y.copy()}
    result = cluster_seed_bootstrap_paired_macro_f1(
        y, pred_a, pred_b, groups, n_resamples=250, seed=13
    )
    assert result["difference"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)
    assert result["n_groups"] == 4
    assert result["n_seeds"] == 3
    assert result["class_subject_support"] == {"0": 4, "1": 4, "2": 4, "3": 4}
    assert all(value == 0.0 for value in result["bootstrap_absent_class_fraction"].values())


def test_crossed_bootstrap_exposes_class_absence_in_patient_resamples():
    y = np.asarray([0, 0, 1, 1, 2, 2, 3])
    groups = np.asarray(["a", "a", "b", "b", "c", "c", "d"])
    pred = {0: y.copy(), 1: y.copy()}
    result = cluster_seed_bootstrap_paired_macro_f1(
        y, pred, pred, groups, n_resamples=1000, seed=9
    )
    assert result["class_subject_support"]["3"] == 1
    assert result["bootstrap_absent_class_fraction"]["3"] > 0.0


def test_crossed_bootstrap_requires_matched_seed_sets():
    y = np.asarray([0, 1, 2, 3])
    groups = np.asarray(["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="same non-empty seed set"):
        cluster_seed_bootstrap_paired_macro_f1(
            y, {0: y}, {1: y}, groups, n_resamples=10
        )


from ecgstudy.stats import cluster_seed_bootstrap_paired_accuracy_multiway


def test_crossed_probe_bootstrap_resamples_patients_and_paired_training_seeds():
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    key_groups = np.asarray(["k1", "k1", "k2", "k2", "k3", "k3", "k4", "k4"])
    filler_groups = np.asarray(["f1", "f2", "f1", "f2", "f1", "f2", "f1", "f2"])
    predictions_a = {seed: y.copy() for seed in (0, 1, 2, 3, 4)}
    predictions_b = {
        0: y.copy(),
        1: np.zeros_like(y),
        2: np.ones_like(y),
        3: np.where(y == 0, 1, 0),
        4: y.copy(),
    }
    result = cluster_seed_bootstrap_paired_accuracy_multiway(
        y, predictions_a, predictions_b, key_groups, filler_groups,
        n_resamples=500, confidence=0.95, seed=23,
    )
    assert result["estimate_a"] == pytest.approx(1.0)
    assert result["estimate_b"] == pytest.approx(0.6)
    assert result["n_key_groups"] == 4
    assert result["n_filler_groups"] == 2
    assert result["n_patient_nodes"] == 6
    assert result["n_seeds"] == 5
    assert result["seed_ids"] == "0,1,2,3,4"
    assert result["n_resamples"] == 500
    assert result["confidence"] == pytest.approx(0.95)
    assert result["interval_type"] == "paired crossed dyadic-patient and training-seed percentile bootstrap"
    assert result["ci_low"] < result["ci_high"]


def test_crossed_probe_bootstrap_is_reproducible():
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    keys = np.asarray(["k1", "k1", "k2", "k2", "k3", "k3", "k4", "k4"])
    fillers = np.asarray(["f1", "f2", "f1", "f2", "f1", "f2", "f1", "f2"])
    predictions_a = {seed: y.copy() for seed in (0, 1, 2)}
    predictions_b = {seed: np.zeros_like(y) for seed in (0, 1, 2)}
    first = cluster_seed_bootstrap_paired_accuracy_multiway(
        y, predictions_a, predictions_b, keys, fillers,
        n_resamples=200, seed=19,
    )
    second = cluster_seed_bootstrap_paired_accuracy_multiway(
        y, predictions_a, predictions_b, keys, fillers,
        n_resamples=200, seed=19,
    )
    assert first == second


def test_crossed_probe_bootstrap_rejects_shared_key_and_filler_patient():
    y = np.asarray([0, 1, 0, 1], dtype=np.int64)
    keys = np.asarray(["a", "a", "b", "b"])
    fillers = np.asarray(["a", "c", "c", "d"])
    predictions = {0: y.copy(), 1: y.copy()}
    with pytest.raises(ValueError, match="must be distinct"):
        cluster_seed_bootstrap_paired_accuracy_multiway(
            y, predictions, predictions, keys, fillers, n_resamples=20,
        )


def test_crossed_probe_bootstrap_rejects_unpaired_seeds():
    y = np.asarray([0, 1, 0, 1], dtype=np.int64)
    keys = np.asarray(["a", "a", "b", "b"])
    fillers = np.asarray(["c", "d", "c", "d"])
    with pytest.raises(ValueError, match="same non-empty seed set"):
        cluster_seed_bootstrap_paired_accuracy_multiway(
            y, {0: y}, {1: y}, keys, fillers, n_resamples=20,
        )


def test_monotonic_gap_bootstrap_uses_shared_patient_and_seed_resamples():
    from ecgstudy.stats import cluster_seed_averaged_monotonic_gap

    y = np.asarray([0, 1, 2, 3] * 4, dtype=np.int64)
    groups = np.asarray(["p1"] * 4 + ["p2"] * 4 + ["p3"] * 4 + ["p4"] * 4)
    windows = (0.8, 3.0, 6.0, 12.0)
    predictions_mamba = {}
    predictions_transformer = {}
    for window_index, window in enumerate(windows):
        predictions_mamba[window] = {}
        predictions_transformer[window] = {}
        for run_seed in (0, 1, 2, 3, 4):
            predictions_mamba[window][run_seed] = y.copy()
            pred = y.copy()
            error_count = window_index + 1
            pred[:error_count] = (pred[:error_count] + 1) % 4
            predictions_transformer[window][run_seed] = pred
    result = cluster_seed_averaged_monotonic_gap(
        y,
        predictions_mamba,
        predictions_transformer,
        groups,
        windows,
        n_resamples=300,
        confidence=0.95,
        seed=19,
    )
    assert result["windows_seconds"] == list(windows)
    assert len(result["window_gaps"]) == 4
    assert len(result["adjacent_differences"]) == 3
    assert result["n_groups"] == 4
    assert result["n_seeds"] == 5
    assert result["seed_ids"] == "0,1,2,3,4"
    assert result["n_resamples"] == 300
    assert result["interval_type"].startswith("joint paired crossed patient and training seed")


def test_monotonic_gap_bootstrap_rejects_seed_mismatch_across_contexts():
    from ecgstudy.stats import cluster_seed_averaged_monotonic_gap

    y = np.asarray([0, 1, 2, 3] * 3, dtype=np.int64)
    groups = np.asarray(["p1"] * 4 + ["p2"] * 4 + ["p3"] * 4)
    windows = (0.8, 3.0, 6.0)
    predictions_a = {
        window: {run_seed: y.copy() for run_seed in (0, 1, 2)}
        for window in windows
    }
    predictions_b = {
        window: {run_seed: y.copy() for run_seed in (0, 1, 2)}
        for window in windows
    }
    predictions_a[6.0] = {0: y.copy(), 1: y.copy(), 3: y.copy()}
    with pytest.raises(ValueError, match="same complete training seed set"):
        cluster_seed_averaged_monotonic_gap(
            y, predictions_a, predictions_b, groups, windows, n_resamples=100
        )
