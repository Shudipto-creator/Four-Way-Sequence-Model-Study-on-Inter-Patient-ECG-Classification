import numpy as np
import pytest

from ecgstudy.probe import verify_probe_sequence_alignment as verify_same_sequences


def example():
    return {
        "y_true": np.asarray([0, 1]),
        "subject_groups": np.asarray(["key_a", "key_b"]),
        "key_subject_groups": np.asarray(["key_a", "key_b"]),
        "filler_subject_groups": np.asarray(["fill_a", "fill_b"]),
        "key_records": np.asarray([100, 101]),
        "key_samples": np.asarray([120, 240]),
        "filler_records": np.asarray([[200, 200], [201, 201]]),
        "filler_samples": np.asarray([[100, 200], [300, 400]]),
        "y_pred": np.asarray([0, 1]),
    }


def test_probe_pairing_checks_exact_filler_annotation_identity():
    reference = example()
    candidate = example()
    verify_same_sequences(reference, candidate, "same probe sequences")
    candidate["filler_samples"] = np.asarray([[100, 201], [300, 400]])
    with pytest.raises(ValueError, match="filler_samples"):
        verify_same_sequences(reference, candidate, "changed filler annotation")


def test_probe_pairing_checks_filler_record_identity():
    reference = example()
    candidate = example()
    candidate["filler_records"] = np.asarray([[200, 202], [201, 201]])
    with pytest.raises(ValueError, match="filler_records"):
        verify_same_sequences(reference, candidate, "changed filler record")


def test_probe_pairing_rejects_legacy_archives_without_filler_identity():
    reference = example()
    candidate = example()
    del candidate["filler_records"]
    with pytest.raises(KeyError):
        verify_same_sequences(reference, candidate, "legacy probe archive")
