import numpy as np
import pandas as pd
from ecgstudy.data.probe import RecallProbeDataset

def test_probe_builder_uses_real_key_beats_n_fillers_and_fixed_query(tmp_path):
    signal_dir = tmp_path / "signals"
    signal_dir.mkdir()
    rows = []
    for record, split in ((1, "train"), (2, "validation"), (3, "test")):
        signal = np.zeros(2000, dtype=np.float32)
        signal[300] = 1.0
        signal[900] = 2.0
        np.save(signal_dir / f"{record:03d}.npy", signal)
        rows.extend([
            {"record": record, "sample": 300, "label": "N", "split": split, "subject_group": f"p{record}"},
            {"record": record, "sample": 900, "label": "V", "split": split, "subject_group": f"p{record}"},
        ])
    index = tmp_path / "index.csv"
    pd.DataFrame(rows).to_csv(index, index=False)
    dataset = RecallProbeDataset(index, signal_dir, "test", distance_beats=2,
                                 examples_per_key=1, seed=5)
    assert len(dataset) == 2
    x, y, metadata = dataset[0]
    assert x.shape == (1, 4 * 288)
    assert int(y) in (0, 1)
    assert metadata["center_sample"] == 3 * 288 + 144
    assert float(x[0, 0, metadata["center_sample"]]) == 3.0
