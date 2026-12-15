"""Map-style datasets for MIT-BIH beat windows and balanced epoch sampling."""
from __future__ import annotations
from pathlib import Path
from typing import Iterator
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from ecgstudy.data.labels import AAMI_CLASSES
from ecgstudy.data.windows import extract_centered_window

LABEL_TO_ID = {label: index for index, label in enumerate(AAMI_CLASSES)}

class MITBIHWindowDataset(Dataset):
    """Lazily slice windows from cached continuous recordings."""
    def __init__(
        self, index_csv: str | Path, signal_dir: str | Path, split: str,
        window_seconds: float, sampling_rate: int = 360,
    ):
        frame = pd.read_csv(index_csv)
        required = {"record", "sample", "label", "split", "subject_group"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Index is missing columns: {sorted(missing)}")
        self.frame = frame.loc[frame["split"] == split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No indexed beats for split {split!r}")
        unknown = set(self.frame["label"]) - set(LABEL_TO_ID)
        if unknown:
            raise ValueError(f"Unknown AAMI labels: {sorted(unknown)}")
        self.signal_dir = Path(signal_dir)
        self.length_samples = int(round(window_seconds * sampling_rate))
        self.window_seconds = float(window_seconds)
        self.sampling_rate = int(sampling_rate)
        if self.length_samples <= 0:
            raise ValueError("window_seconds must be positive")
        self._signals: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.frame)

    def _signal(self, record: int) -> np.ndarray:
        if record not in self._signals:
            path = self.signal_dir / f"{int(record):03d}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Missing preprocessed record cache: {path}")
            self._signals[record] = np.load(path, mmap_mode="r", allow_pickle=False)
        return self._signals[record]

    def __getitem__(self, index: int):
        row = self.frame.iloc[int(index)]
        record, sample = int(row.record), int(row["sample"])
        window = extract_centered_window(self._signal(record), sample, self.length_samples)
        x = torch.from_numpy(np.array(window, dtype=np.float32, copy=True)).unsqueeze(0)
        y = torch.tensor(LABEL_TO_ID[str(row.label)], dtype=torch.long)
        metadata = {
            "record": record,
            "sample": sample,
            "subject_group": str(row.subject_group),
            "label": str(row.label),
        }
        return x, y, metadata

    @property
    def labels(self) -> np.ndarray:
        return self.frame["label"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)

    @property
    def records(self) -> np.ndarray:
        return self.frame["record"].to_numpy(dtype=np.int64)


def epoch_capped_indices(
    labels: np.ndarray, normal_class_id: int = 0, normal_cap: int = 20000,
    seed: int = 0,
) -> np.ndarray:
    """Keep all non-normal examples and sample a fresh, capped normal subset."""
    labels = np.asarray(labels, dtype=np.int64)
    abnormal = np.flatnonzero(labels != normal_class_id)
    normal = np.flatnonzero(labels == normal_class_id)
    if normal_cap < 0:
        raise ValueError("normal_cap must be non-negative")
    rng = np.random.default_rng(seed)
    if normal.size > normal_cap:
        normal = rng.choice(normal, size=normal_cap, replace=False)
    selected = np.concatenate([abnormal, normal])
    rng.shuffle(selected)
    return selected.astype(np.int64, copy=False)


class EpochCappedSampler(Sampler[int]):
    """Sampler that refreshes the majority-class subset deterministically per epoch."""
    def __init__(
        self, dataset: MITBIHWindowDataset, normal_cap: int = 20000, seed: int = 0,
    ):
        self.dataset = dataset
        self.normal_cap = int(normal_cap)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        indices = epoch_capped_indices(
            self.dataset.labels, normal_cap=self.normal_cap, seed=self.seed + self.epoch
        )
        return iter(indices.tolist())

    def __len__(self) -> int:
        abnormal = int(np.count_nonzero(self.dataset.labels != 0))
        normal = int(np.count_nonzero(self.dataset.labels == 0))
        return abnormal + min(normal, self.normal_cap)
