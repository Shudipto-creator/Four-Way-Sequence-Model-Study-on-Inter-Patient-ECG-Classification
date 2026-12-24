import numpy as np
import pytest

from ecgstudy.stats import verify_prediction_alignment as verify_aligned


def example():
    return {
        "y_true": np.array([0, 1]),
        "y_pred": np.array([0, 0]),
        "subject_groups": np.array(["a", "a"]),
        "records": np.array([101, 101]),
        "samples": np.array([100, 200]),
    }


def test_same_labels_do_not_prove_beat_alignment():
    a = example()
    b = example()
    b["samples"] = np.array([101, 201])
    with pytest.raises(ValueError, match="Beat identities"):
        verify_aligned(a, b, "different beats")


def test_identical_beat_ids_allow_different_predictions():
    a = example()
    b = example()
    b["y_pred"] = np.array([0, 1])
    verify_aligned(a, b, "same beats")


def test_missing_prediction_rows_fail():
    a = example()
    b = example()
    b["y_pred"] = np.array([0])
    with pytest.raises(ValueError, match="Invalid y_pred shape"):
        verify_aligned(a, b, "missing prediction")
