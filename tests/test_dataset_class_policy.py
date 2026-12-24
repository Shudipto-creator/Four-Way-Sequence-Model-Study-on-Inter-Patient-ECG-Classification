import numpy as np
import pandas as pd
import pytest

from ecgstudy.data.datasets import MITBIHWindowDataset


def make_index(tmp_path):
    signal_dir = tmp_path / "signals"
    signal_dir.mkdir()
    np.save(signal_dir / "100.npy", np.linspace(-1, 1, 240, dtype=np.float32))
    rows = []
    for index, label in enumerate(("N", "S", "V", "F", "Q")):
        rows.append({
            "record": 100,
            "sample": 40 + 30 * index,
            "symbol": label,
            "label": label,
            "split": "train",
            "subject_group": "subject_100",
        })
    path = tmp_path / "index.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    frame.to_csv(tmp_path / "index_train.csv", index=False)
    return path, signal_dir


def test_primary_four_class_dataset_excludes_q_from_targets(tmp_path):
    index, signals = make_index(tmp_path)
    dataset = MITBIHWindowDataset(
        index, signals, "train", 0.1, 360,
        include_classes=("N", "S", "V", "F"),
    )
    assert dataset.class_names == ("N", "S", "V", "F")
    assert len(dataset) == 4
    np.testing.assert_array_equal(dataset.labels, np.asarray([0, 1, 2, 3]))
    assert dataset.excluded_class_support == {"Q": 1}
    assert dataset.split_class_support == {"N": 1, "S": 1, "V": 1, "F": 1, "Q": 1}
    assert int(dataset[3][1]) == 3
    assert dataset[3][2]["label"] == "F"


def test_default_dataset_retains_all_five_aami_classes(tmp_path):
    index, signals = make_index(tmp_path)
    dataset = MITBIHWindowDataset(index, signals, "train", 0.1, 360)
    assert dataset.class_names == ("N", "S", "V", "F", "Q")
    np.testing.assert_array_equal(dataset.labels, np.asarray([0, 1, 2, 3, 4]))
    assert dataset.excluded_class_support == {}


def test_dataset_rejects_duplicate_or_unknown_class_policy(tmp_path):
    index, signals = make_index(tmp_path)
    with pytest.raises(ValueError, match="unique"):
        MITBIHWindowDataset(
            index, signals, "train", 0.1, 360,
            include_classes=("N", "N"),
        )
    with pytest.raises(ValueError, match="unknown AAMI"):
        MITBIHWindowDataset(
            index, signals, "train", 0.1, 360,
            include_classes=("N", "Z"),
        )
