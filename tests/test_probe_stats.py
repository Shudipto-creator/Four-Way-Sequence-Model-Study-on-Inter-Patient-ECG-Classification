import numpy as np
import pytest
from ecgstudy.probe import (
    bootstrap_accuracy_interval,
    bootstrap_accuracy_interval_multiway,
)
from ecgstudy.stats import (
    bootstrap_seed_averaged_accuracy_multiway,
    cluster_bootstrap_seed_averaged_paired_accuracy_multiway,
)

def test_probe_accuracy_bootstrap_uses_subject_clusters():
    y = np.asarray([0, 1, 0, 1, 0, 1])
    p = y.copy()
    groups = np.asarray(["a", "a", "b", "b", "c", "c"])
    low, high = bootstrap_accuracy_interval(
        y, p, groups=groups, n_resamples=100, seed=4
    )
    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)

def test_probe_accuracy_bootstrap_requires_multiple_subjects():
    y = np.asarray([0, 1, 0])
    with pytest.raises(ValueError, match="two independent"):
        bootstrap_accuracy_interval(y, y, groups=np.asarray(["a", "a", "a"]))



def test_probe_bootstrap_resamples_key_and_filler_patients():
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    prediction = y.copy()
    key_groups = np.asarray(["k1", "k1", "k2", "k2", "k3", "k3", "k4", "k4"])
    filler_groups = np.asarray(["f1", "f2", "f1", "f2", "f3", "f4", "f3", "f4"])
    low, high = bootstrap_accuracy_interval_multiway(
        y, prediction, key_groups, filler_groups, n_resamples=200, seed=9,
    )
    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)


def test_multiway_probe_bootstrap_rejects_same_key_and_filler_subject():
    y = np.asarray([0, 1, 0, 1])
    with pytest.raises(ValueError, match="distinct"):
        bootstrap_accuracy_interval_multiway(
            y, y, np.asarray(["a", "a", "b", "b"]),
            np.asarray(["a", "c", "b", "d"]),
        )


def test_multiway_bootstrap_shares_weights_when_patient_appears_in_both_roles():
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    prediction = y.copy()
    key_groups = np.asarray(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"])
    filler_groups = np.asarray(["p3", "p4", "p4", "p1", "p1", "p2", "p2", "p3"])
    low, high = bootstrap_accuracy_interval_multiway(
        y, prediction, key_groups, filler_groups, n_resamples=200, seed=17,
    )
    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)



def test_seed_averaged_probe_accuracy_uses_multiway_patient_bootstrap():
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    key_groups = np.asarray(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"])
    filler_groups = np.asarray(["p3", "p4", "p4", "p1", "p1", "p2", "p2", "p3"])
    predictions = {0: y.copy(), 1: y.copy()}
    result = bootstrap_seed_averaged_accuracy_multiway(
        y, predictions, key_groups, filler_groups, n_resamples=200, seed=21,
    )
    assert result["estimate"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)
    assert result["n_key_groups"] == 4
    assert result["n_filler_groups"] == 4
    assert result["n_subjects_union"] == 4
    assert result["n_seeds"] == 2



def test_two_way_bootstrap_is_symmetric_to_swapping_patient_roles():
    y = np.asarray([0, 1, 0, 1, 1, 1, 0, 0])
    key_groups = np.asarray(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"])
    filler_groups = np.asarray(["p3", "p4", "p4", "p1", "p1", "p2", "p2", "p3"])
    predictions = {
        0: np.asarray([0, 0, 0, 1, 0, 1, 1, 0]),
        1: np.asarray([0, 1, 1, 1, 1, 0, 0, 0]),
    }
    first = bootstrap_seed_averaged_accuracy_multiway(
        y, predictions, key_groups, filler_groups, n_resamples=500, seed=83,
    )
    second = bootstrap_seed_averaged_accuracy_multiway(
        y, predictions, filler_groups, key_groups, n_resamples=500, seed=83,
    )
    assert first["estimate"] == pytest.approx(second["estimate"])
    assert first["ci_low"] == pytest.approx(second["ci_low"])
    assert first["ci_high"] == pytest.approx(second["ci_high"])



def test_per_seed_two_way_bootstrap_is_symmetric_to_swapping_roles():
    y = np.asarray([0, 1, 0, 1, 1, 1, 0, 0])
    prediction = np.asarray([0, 0, 0, 1, 0, 1, 1, 0])
    key_groups = np.asarray(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"])
    filler_groups = np.asarray(["p3", "p4", "p4", "p1", "p1", "p2", "p2", "p3"])
    first = bootstrap_accuracy_interval_multiway(
        y, prediction, key_groups, filler_groups, n_resamples=500, seed=83,
    )
    second = bootstrap_accuracy_interval_multiway(
        y, prediction, filler_groups, key_groups, n_resamples=500, seed=83,
    )
    assert first[0] == pytest.approx(second[0])
    assert first[1] == pytest.approx(second[1])



def test_paired_two_way_bootstrap_is_symmetric_to_swapping_roles():
    y = np.asarray([0, 1, 0, 1, 1, 1, 0, 0])
    key_groups = np.asarray(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"])
    filler_groups = np.asarray(["p3", "p4", "p4", "p1", "p1", "p2", "p2", "p3"])
    predictions_a = {
        0: np.asarray([0, 0, 0, 1, 0, 1, 1, 0]),
        1: np.asarray([0, 1, 1, 1, 1, 0, 0, 0]),
    }
    predictions_b = {
        0: np.asarray([0, 1, 0, 0, 1, 1, 0, 0]),
        1: np.asarray([1, 1, 0, 1, 1, 0, 1, 0]),
    }
    first = cluster_bootstrap_seed_averaged_paired_accuracy_multiway(
        y, predictions_a, predictions_b, key_groups, filler_groups,
        n_resamples=500, seed=91,
    )
    second = cluster_bootstrap_seed_averaged_paired_accuracy_multiway(
        y, predictions_a, predictions_b, filler_groups, key_groups,
        n_resamples=500, seed=91,
    )
    assert first["difference"] == pytest.approx(second["difference"])
    assert first["ci_low"] == pytest.approx(second["ci_low"])
    assert first["ci_high"] == pytest.approx(second["ci_high"])
