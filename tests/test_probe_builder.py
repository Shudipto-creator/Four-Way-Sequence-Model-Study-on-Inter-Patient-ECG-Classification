import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ecgstudy.data.probe import RecallProbeDataset
from ecgstudy.probe import evaluate_probe
from ecgstudy.models.readout import SequenceReadout


def make_probe_fixture(tmp_path):
    signal_dir = tmp_path / "signals"
    signal_dir.mkdir()
    rows = []
    records_by_split = {
        "train": (1, 2),
        "validation": (3, 4),
        "test": (5, 6),
    }
    annotation_positions = [
        (250 + 250 * index, "N") for index in range(16)
    ] + [(4500, "V")]
    for split, records in records_by_split.items():
        for record in records:
            signal = np.zeros(5000, dtype=np.float32)
            for position, label in annotation_positions:
                signal[position] = 1.0 if label == "N" else 2.0
                rows.append({
                    "record": record,
                    "sample": position,
                    "label": label,
                    "split": split,
                    "subject_group": f"p{record}",
                })
            np.save(signal_dir / f"{record:03d}.npy", signal)
    index = tmp_path / "index.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(index, index=False)
    for split_name in ("train", "validation", "test"):
        frame.loc[frame["split"] == split_name].reset_index(drop=True).to_csv(
            index.with_name(f"index_{split_name}.csv"), index=False
        )
    return index, signal_dir


def test_probe_builder_uses_distinct_key_and_n_filler_patients_without_reuse(tmp_path):
    index, signal_dir = make_probe_fixture(tmp_path)
    dataset = RecallProbeDataset(
        index, signal_dir, "test",
        distance_beats=2, examples_per_key=3, seed=5,
    )
    assert len(dataset) == 6
    x, y, metadata = dataset[0]
    assert x.shape == (1, 4 * 288)
    assert int(y) in (0, 1)
    assert metadata["center_sample"] == 3 * 288 + 144
    assert float(x[0, metadata["center_sample"]]) == 3.0
    assert metadata["key_subject_group"] != metadata["filler_subject_group"]

    for example in dataset.examples:
        _key, _record, _sample, key_subject, filler_subject, filler_beats = example
        assert key_subject != filler_subject
        assert len(filler_beats) == 2
        assert len({
            (int(record), int(sample)) for record, sample in filler_beats
        }) == len(filler_beats)


def test_probe_evaluation_preserves_both_subject_sources(tmp_path):
    index, signal_dir = make_probe_fixture(tmp_path)
    dataset = RecallProbeDataset(
        index, signal_dir, "test",
        distance_beats=2, examples_per_key=2, seed=7,
    )

    class TinyProbe(nn.Module):
        def forward(self, x, center_sample=None):
            batch = x.shape[0]
            return torch.zeros(batch, 2, device=x.device)

    result = evaluate_probe(
        TinyProbe(),
        DataLoader(dataset, batch_size=2, shuffle=False),
        device="cpu",
    )
    assert result["n_test"] == 4
    assert len(result["key_subject_groups"]) == 4
    assert len(result["filler_subject_groups"]) == 4
    assert np.all(result["key_subject_groups"] != result["filler_subject_groups"])
    assert len(result["key_records"]) == 4
    assert len(result["key_samples"]) == 4
    assert result["filler_records"].shape == (4, 2)
    assert result["filler_samples"].shape == (4, 2)
    for records, samples in zip(
        result["filler_records"], result["filler_samples"], strict=True
    ):
        assert len(set(zip(records.tolist(), samples.tolist(), strict=True))) == 2


def test_query_readout_covers_all_36_tokens_in_a_288_sample_marker():
    tokens = np.zeros((1, 80, 1), dtype=np.float32)
    tokens[:, 36:72, :] = 1.0
    readout = SequenceReadout(
        1, patch_size=8, mode="query", query_length_samples=288
    )
    result = readout(
        torch.from_numpy(tokens), input_length=640, center_sample=432
    )
    torch.testing.assert_close(result, torch.ones((1, 1)))
