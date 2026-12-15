import numpy as np
import pytest
from ecgstudy.probe import (
    bootstrap_accuracy_interval,
    bootstrap_accuracy_interval_multiway,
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
