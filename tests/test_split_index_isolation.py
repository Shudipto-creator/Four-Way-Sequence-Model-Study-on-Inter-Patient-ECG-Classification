import numpy as np
import pandas as pd
import pytest

from ecgstudy.data.datasets import MITBIHWindowDataset


def make_split_index(tmp_path, split="train", wrong_split=None):
    signals = tmp_path / "signals"
    signals.mkdir(exist_ok=True)
    np.save(signals / "100.npy", np.linspace(-1, 1, 240, dtype=np.float32))
    rows = [{
        "record": 100, "sample": 40, "label": "N",
        "split": wrong_split or split, "subject_group": "subject_100",
    }]
    full = tmp_path / "mitbih_index_strict_subject.csv"
    pd.DataFrame(rows).to_csv(full, index=False)
    return full, signals


def test_dataset_refuses_combined_index_without_split_specific_index(tmp_path):
    full, signals = make_split_index(tmp_path)
    with pytest.raises(FileNotFoundError, match="Split isolated index is missing"):
        MITBIHWindowDataset(full, signals, "train", 0.1, 360)


def test_dataset_refuses_split_index_containing_other_split_rows(tmp_path):
    full, signals = make_split_index(tmp_path, split="train", wrong_split="test")
    pd.DataFrame([{
        "record": 100, "sample": 40, "label": "N",
        "split": "test", "subject_group": "subject_100",
    }]).to_csv(tmp_path / "mitbih_index_strict_subject_train.csv", index=False)
    with pytest.raises(ValueError, match="outside 'train'"):
        MITBIHWindowDataset(full, signals, "train", 0.1, 360)
