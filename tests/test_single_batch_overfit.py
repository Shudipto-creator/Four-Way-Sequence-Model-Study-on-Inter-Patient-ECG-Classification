"""Tests for the four-class G3 training-only balanced subset."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "single_batch_overfit.py"
SPEC = importlib.util.spec_from_file_location("g3_single_batch_overfit", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load G3 script from {SCRIPT_PATH}")
G3_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G3_MODULE)

balanced_subset = G3_MODULE.balanced_subset
validate_g3_request = G3_MODULE.validate_g3_request
REGISTERED_MODELS = G3_MODULE.REGISTERED_MODELS


def test_g3_selects_unique_balanced_four_class_primary_batch():
    labels = np.repeat(np.arange(4, dtype=np.int64), [100, 40, 50, 30])
    indices, counts = balanced_subset(labels, total_samples=64, seed=71, num_classes=4)

    assert len(indices) == 64
    assert len(set(indices)) == 64
    assert counts == {0: 16, 1: 16, 2: 16, 3: 16}
    assert set(labels[np.asarray(indices)].tolist()) == {0, 1, 2, 3}


def test_g3_subset_is_reproducible_for_fixed_seed():
    labels = np.repeat(np.arange(4, dtype=np.int64), [80, 40, 30, 20])
    first, first_counts = balanced_subset(labels, total_samples=64, seed=17, num_classes=4)
    second, second_counts = balanced_subset(labels, total_samples=64, seed=17, num_classes=4)
    assert first == second
    assert first_counts == second_counts


def test_g3_fails_instead_of_duplicating_rare_primary_class():
    labels = np.asarray([0] * 100 + [1] * 5 + [2] * 40 + [3] * 40)
    with pytest.raises(RuntimeError, match="AAMI class 1"):
        balanced_subset(labels, total_samples=64, seed=71, num_classes=4)


def test_g3_rejects_excluded_q_or_unknown_class_ids():
    labels = np.asarray([0] * 20 + [1] * 20 + [2] * 20 + [3] * 20 + [4] * 4)
    with pytest.raises(ValueError, match="outside the configured primary task"):
        balanced_subset(labels, total_samples=64, seed=71, num_classes=4)


def test_g3_requires_all_four_registered_models():
    validate_g3_request(list(REGISTERED_MODELS), epochs=100, samples=64, num_classes=4)
    with pytest.raises(ValueError, match="exactly the four"):
        validate_g3_request(["bilstm", "transformer", "mamba"], 100, 64, 4)


def test_g3_requires_three_epoch_minimum():
    with pytest.raises(ValueError, match="at least three epochs"):
        validate_g3_request(list(REGISTERED_MODELS), epochs=2, samples=64, num_classes=4)


def test_g3_requires_fixed_64_example_batch():
    validate_g3_request(list(REGISTERED_MODELS), epochs=100, samples=64, num_classes=4)
    with pytest.raises(ValueError, match="exactly 64"):
        validate_g3_request(list(REGISTERED_MODELS), epochs=100, samples=80, num_classes=4)
