import pytest
from ecgstudy.data.splits import (
    CANONICAL_DS1, CANONICAL_DS2, assert_subject_disjoint,
    resolve_mitbih_splits, subject_group,
)

VALIDATION = (114, 115, 119, 124, 203)

def test_strict_subject_split_has_no_record_or_subject_overlap():
    split = resolve_mitbih_splits("strict_subject", VALIDATION)
    assert 201 in split.train_records
    assert 202 in split.train_records
    assert 202 not in split.test_records
    assert len(split.test_records) == 21
    assert set(split.validation_records).isdisjoint(split.test_records)
    assert_subject_disjoint(split)

def test_canonical_record_split_preserves_published_record_lists():
    split = resolve_mitbih_splits("canonical_record", VALIDATION)
    assert set(split.development_records) == set(CANONICAL_DS1)
    assert set(split.test_records) == set(CANONICAL_DS2)
    assert 201 in split.train_records
    assert 202 in split.test_records
    with pytest.raises(AssertionError, match="Subject overlap"):
        assert_subject_disjoint(split)

def test_shared_subject_records_are_grouped():
    assert subject_group(201) == subject_group(202)
    assert subject_group(100) != subject_group(103)

def test_invalid_validation_records_are_rejected():
    with pytest.raises(ValueError):
        resolve_mitbih_splits("strict_subject", [100])
    with pytest.raises(ValueError):
        resolve_mitbih_splits("strict_subject", [114, 114])
