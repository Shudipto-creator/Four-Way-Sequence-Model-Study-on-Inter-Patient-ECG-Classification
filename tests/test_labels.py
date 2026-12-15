import numpy as np
import pandas as pd
import pytest
from ecgstudy.data.labels import aami_label, ptbxl_superclass_targets, validate_aami_label_map

@pytest.mark.parametrize(("symbol", "expected"), [
    ("N", "N"), ("L", "N"), ("R", "N"), ("e", "N"), ("j", "N"),
    ("A", "S"), ("a", "S"), ("J", "S"), ("S", "S"),
    ("V", "V"), ("E", "V"), ("F", "F"), ("/", "Q"), ("f", "Q"), ("Q", "Q"),
])
def test_aami_symbol_mapping(symbol, expected):
    assert aami_label(symbol) == expected

def test_non_beat_annotation_is_ignored():
    assert aami_label("+") is None
    assert aami_label("~") is None
    assert aami_label(" ") is None

def test_mapping_has_no_duplicate_symbols():
    validate_aami_label_map()

def test_ptbxl_superclass_target_and_likelihood_threshold():
    statements = pd.DataFrame(
        {"diagnostic_class": ["MI", "NORM", None]},
        index=["IMI", "NORM", "OTHER"],
    )
    target = ptbxl_superclass_targets({"IMI": 100.0, "NORM": 80.0}, statements)
    assert target.dtype == np.float32
    assert target.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    thresholded = ptbxl_superclass_targets({"IMI": 20.0}, statements, likelihood_threshold=50)
    assert thresholded.sum() == 0

def test_malformed_scp_codes_raise():
    statements = pd.DataFrame({"diagnostic_class": ["MI"]}, index=["IMI"])
    with pytest.raises(ValueError):
        ptbxl_superclass_targets("__import__('os').system('echo no')", statements)
