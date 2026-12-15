import numpy as np
import pytest
from ecgstudy.probe import bootstrap_accuracy_interval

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
