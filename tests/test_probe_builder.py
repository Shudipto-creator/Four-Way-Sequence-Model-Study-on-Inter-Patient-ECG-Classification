import numpy as np
import pandas as pd

from ecgstudy.data.probe import RecallProbeDataset
from ecgstudy.models.readout import SequenceReadout


def test_probe_builder_uses_real_key_beats_n_fillers_and_fixed_query(tmp_path):
    signal_dir = tmp_path / "signals"
    signal_dir.mkdir()
    rows = []
    annotation_positions = [(300, "N"), (900, "N"), (1500, "N"), (2100, "V")]
    for record, split in ((1, "train"), (2, "validation"), (3, "test")):
        signal = np.zeros(3000, dtype=np.float32)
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
    pd.DataFrame(rows).to_csv(index, index=False)
    dataset = RecallProbeDataset(
        index, signal_dir, "test",
        distance_beats=2, examples_per_key=1, seed=5,
    )
    assert len(dataset) == 2
    x, y, metadata = dataset[0]
    assert x.shape == (1, 4 * 288)
    assert int(y) in (0, 1)
    assert metadata["center_sample"] == 3 * 288 + 144
    assert float(x[0, metadata["center_sample"]]) == 3.0
    assert metadata["key_subject_group"] == "p3"


def test_query_readout_covers_all_36_tokens_in_a_288_sample_marker():
    tokens = np.zeros((1, 80, 1), dtype=np.float32)
    tokens[:, 36:72, :] = 1.0
    readout = SequenceReadout(1, patch_size=8, mode="query", query_length_samples=288)
    import torch
    result = readout(torch.from_numpy(tokens), input_length=640, center_sample=432)
    torch.testing.assert_close(result, torch.ones((1, 1)))
