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
    with pytest.raises(ValueError, match="y_pred shape"):
        verify_aligned(a, b, "missing prediction")



def test_alignment_rejects_different_record_even_when_sample_matches():
    a = example()
    b = example()
    b["records"] = np.asarray([102, 101])
    with pytest.raises(ValueError, match="records"):
        verify_aligned(a, b, "different record")


def test_alignment_rejects_reordered_rows():
    a = example()
    b = example()
    for field in ("y_true", "subject_groups", "records", "samples"):
        b[field] = b[field][::-1]
    with pytest.raises(ValueError):
        verify_aligned(a, b, "reordered rows")



def test_alignment_rejects_duplicate_beat_ids_within_bundle():
    a = example()
    a["samples"] = np.asarray([100, 100])
    with pytest.raises(ValueError, match="duplicate beat identities"):
        verify_aligned(a, example(), "duplicate rows")


def test_alignment_rejects_one_record_assigned_to_multiple_subjects():
    a = example()
    a["subject_groups"] = np.asarray(["a", "b"])
    with pytest.raises(ValueError, match="multiple subjects"):
        verify_aligned(a, example(), "inconsistent record identity")


def test_alignment_rejects_non_integer_beat_ids():
    a = example()
    a["samples"] = np.asarray([100.0, 200.0])
    with pytest.raises(ValueError, match="must be integers"):
        verify_aligned(a, example(), "invalid identity type")
