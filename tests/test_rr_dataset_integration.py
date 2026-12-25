from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.data.rr_features import (
    RR_FEATURE_NAMES,
    RRFeatureStandardizer,
    derive_rr_features,
)


def write_split(tmp_path: Path, labels=None):
    labels = labels or ["N", "Q", "V", "S"]
    frame = pd.DataFrame({
        "record": [100, 100, 100, 100],
        "sample": [100, 200, 500, 900],
        "label": labels,
        "split": ["train"] * 4,
        "subject_group": ["patient_100"] * 4,
    })
    index_path = tmp_path / "mitbih_index_strict_subject.csv"
    frame.to_csv(
        index_path.with_name("mitbih_index_strict_subject_train.csv"), index=False
    )
    signal_dir = tmp_path / "signals"
    signal_dir.mkdir()
    np.save(signal_dir / "100.npy", np.linspace(-1, 1, 1200, dtype=np.float32))
    return index_path, frame, signal_dir


def make_rr_table(frame, path):
    positions = frame[["record", "sample"]].copy()
    targets = frame.loc[
        frame["label"].isin(("N", "S", "V")), ["record", "sample"]
    ].reset_index(drop=True)
    raw = derive_rr_features(positions, targets, sampling_rate_hz=360)
    scaler = RRFeatureStandardizer().fit(raw)
    transformed = scaler.transform(raw)
    table = targets.copy()
    for i, name in enumerate(RR_FEATURE_NAMES):
        table[name] = transformed[:, i]
    table.to_csv(path, index=False)
    return table


def test_dataset_attaches_rr_features_after_target_class_filtering(tmp_path):
    index_path, frame, signal_dir = write_split(tmp_path)
    rr_path = tmp_path / "rr_features.csv"
    table = make_rr_table(frame, rr_path)
    dataset = MITBIHWindowDataset(
        index_path, signal_dir, "train", 0.8, 360,
        include_classes=("N", "S", "V"), rr_feature_csv=rr_path,
    )

    assert len(dataset) == 3
    assert dataset.rr_feature_dim == len(RR_FEATURE_NAMES)
    x, y, metadata = dataset[1]
    assert x.shape == (1, 288)
    assert y.item() in {0, 1, 2}
    assert metadata["rr_features"].shape == (len(RR_FEATURE_NAMES),)
    expected = table.loc[table["sample"] == metadata["sample"], list(RR_FEATURE_NAMES)].iloc[0]
    torch.testing.assert_close(
        metadata["rr_features"],
        torch.tensor(expected.to_numpy(), dtype=torch.float32),
    )


def test_dataset_rejects_incomplete_or_duplicate_rr_identity_coverage(tmp_path):
    index_path, frame, signal_dir = write_split(tmp_path)
    rr_path = tmp_path / "rr_features.csv"
    table = make_rr_table(frame, rr_path)
    table.iloc[:-1].to_csv(rr_path, index=False)
    with pytest.raises(ValueError, match="identity coverage differs"):
        MITBIHWindowDataset(
            index_path, signal_dir, "train", 0.8, 360,
            include_classes=("N", "S", "V"), rr_feature_csv=rr_path,
        )

    table = make_rr_table(frame, rr_path)
    pd.concat([table, table.iloc[[0]]], ignore_index=True).to_csv(rr_path, index=False)
    with pytest.raises(ValueError, match="duplicate record and sample"):
        MITBIHWindowDataset(
            index_path, signal_dir, "train", 0.8, 360,
            include_classes=("N", "S", "V"), rr_feature_csv=rr_path,
        )


def test_dataset_requires_exact_identities_for_in_memory_rr_arrays(tmp_path):
    index_path, frame, signal_dir = write_split(tmp_path)
    positions = frame[["record", "sample"]].copy()
    features = derive_rr_features(positions, positions, sampling_rate_hz=360)
    identities = positions.to_numpy(dtype=np.int64)

    with pytest.raises(ValueError, match="identities are required"):
        MITBIHWindowDataset(
            index_path, signal_dir, "train", 0.8, 360,
            include_classes=("N", "Q", "V", "S"),
            rr_features=features,
        )

    with pytest.raises(ValueError, match="exactly match dataset record and sample order"):
        MITBIHWindowDataset(
            index_path, signal_dir, "train", 0.8, 360,
            include_classes=("N", "Q", "V", "S"),
            rr_features=features,
            rr_feature_identities=identities[::-1],
        )

    dataset = MITBIHWindowDataset(
        index_path, signal_dir, "train", 0.8, 360,
        include_classes=("N", "Q", "V", "S"),
        rr_features=features,
        rr_feature_identities=identities,
    )
    assert len(dataset) == len(identities)


def test_primary_dataset_does_not_attach_rr_features_unless_explicitly_requested(tmp_path):
    index_path, _frame, signal_dir = write_split(tmp_path)
    dataset = MITBIHWindowDataset(
        index_path, signal_dir, "train", 0.8, 360,
        include_classes=("N", "S", "V"),
    )
    _x, _y, metadata = dataset[0]
    assert "rr_features" not in metadata
    assert dataset.rr_feature_dim == 0



def test_rr_only_dataset_does_not_open_or_extract_waveform(tmp_path, monkeypatch):
    from torch.utils.data import DataLoader

    from ecgstudy.models.supplemental import build_supplemental_model

    index_path, frame, signal_dir = write_split(tmp_path)
    rr_path = tmp_path / "rr_features.csv"
    make_rr_table(frame, rr_path)
    dataset = MITBIHWindowDataset(
        index_path, signal_dir, "train", 12.0, 360,
        include_classes=("N", "S", "V"),
        rr_feature_csv=rr_path,
        include_waveform=False,
    )

    def forbidden_signal_read(_record):
        raise AssertionError("RR only mode attempted to load a waveform record.")

    monkeypatch.setattr(dataset, "_signal", forbidden_signal_read)
    waveform_placeholder, target, metadata = dataset[0]
    assert waveform_placeholder.shape == (0,)
    assert target.item() in {0, 1, 2}
    assert metadata["waveform_loaded"] is False
    assert metadata["rr_features"].shape == (len(RR_FEATURE_NAMES),)

    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    model = build_supplemental_model("rr_only", {
        "model": {"d_model": 32, "patch_size": 8, "dropout": 0.0}
    })
    logits = model(batch[0], rr_features=batch[2]["rr_features"])
    assert logits.shape == (2, 4)
