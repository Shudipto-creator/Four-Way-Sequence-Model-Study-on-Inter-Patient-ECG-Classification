"""Tests for the G3 training-only balanced subset."""
from __future__ import annotations

import numpy as np
import pytest

from ecgstudy.data.labels import AAMI_CLASSES, AAMI_MACRO_CLASSES
from scripts.single_batch_overfit import balanced_subset


def test_g3_selects_64_unique_examples_balanced_over_primary_classes():
    labels = np.array(
        [0] * 100 + [1] * 40 + [2] * 50 + [3] * 30 + [4] * 4,
        dtype=np.int64,
    )

    indices, counts = balanced_subset(labels, total_samples=64, seed=71)

    assert len(indices) == 64
    assert len(set(indices)) == 64
    assert counts == {name: 16 for name in AAMI_MACRO_CLASSES}

    selected_labels = labels[np.asarray(indices)]
    for class_name in AAMI_MACRO_CLASSES:
        class_id = AAMI_CLASSES.index(class_name)
        assert int(np.count_nonzero(selected_labels == class_id)) == 16

    # Q is present in the full training labels but is not duplicated into G3.
    assert int(np.count_nonzero(labels == AAMI_CLASSES.index("Q"))) == 4
    assert AAMI_CLASSES.index("Q") not in set(selected_labels.tolist())


def test_g3_subset_is_reproducible_for_a_fixed_seed():
    labels = np.repeat(np.arange(5, dtype=np.int64), [80, 40, 40, 40, 4])

    first, first_counts = balanced_subset(labels, total_samples=64, seed=17)
    second, second_counts = balanced_subset(labels, total_samples=64, seed=17)

    assert first == second
    assert first_counts == second_counts


def test_g3_fails_when_a_primary_class_cannot_fill_its_quota():
    labels = np.array([0] * 100 + [1] * 10 + [2] * 30 + [3] * 30 + [4] * 4)

    with pytest.raises(RuntimeError, match="Primary AAMI class S"):
        balanced_subset(labels, total_samples=64, seed=71)
