"""Synthetic exact-recall probe built from real MIT-BIH beat segments.

This benchmark is diagnostic only. It does not represent a clinical classification task.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from ecgstudy.data.datasets import LABEL_TO_ID
from ecgstudy.data.windows import extract_centered_window

class RecallProbeDataset(Dataset):
    """Build KEY + N-only filler + fixed QUERY-marker sequences for one distance."""
    def __init__(
        self, index_csv: str | Path, signal_dir: str | Path, split: str,
        distance_beats: int, examples_per_key: int = 64, seed: int = 0,
        beat_samples: int = 288, sampling_rate: int = 360,
    ):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        if distance_beats < 1 or examples_per_key < 1:
            raise ValueError("distance_beats and examples_per_key must be positive")
        self.index = pd.read_csv(index_csv)
        required = {"record", "sample", "label", "split", "subject_group"}
        if required - set(self.index.columns):
            raise ValueError(f"Index CSV lacks fields: {sorted(required - set(self.index.columns))}")
        self.index = self.index.loc[self.index["split"] == split].reset_index(drop=True)
        self.record_to_subject = (
            self.index[["record", "subject_group"]].drop_duplicates("record")
            .set_index("record")["subject_group"].astype(str).to_dict()
        )
        self.signal_dir = Path(signal_dir)
        self.distance = int(distance_beats)
        self.beat_samples = int(beat_samples)
        self.sampling_rate = int(sampling_rate)
        self._signals: dict[int, np.ndarray] = {}
        rng = np.random.default_rng(seed)
        self.key_pools = {
            0: self.index.loc[self.index.label == "N", ["record", "sample"]].to_numpy(dtype=np.int64),
            1: self.index.loc[self.index.label == "V", ["record", "sample"]].to_numpy(dtype=np.int64),
        }
        self.filler_pool = self.index.loc[
            self.index.label == "N", ["record", "sample"]
        ].to_numpy(dtype=np.int64)
        for key, pool in self.key_pools.items():
            if len(pool) == 0:
                raise ValueError(f"Split {split!r} has no {('N','V')[key]} key prototypes")
        if len(self.filler_pool) == 0:
            raise ValueError(f"Split {split!r} has no N-class filler beats")
        self.examples: list[tuple[int, int, np.ndarray]] = []
        for key_class, pool in self.key_pools.items():
            selected_keys = rng.choice(len(pool), size=examples_per_key, replace=len(pool) < examples_per_key)
            for key_index in selected_keys:
                filler_indices = rng.choice(
                    len(self.filler_pool), size=self.distance, replace=len(self.filler_pool) < self.distance
                )
                self.examples.append((key_class, int(key_index), filler_indices.astype(np.int64)))
        rng.shuffle(self.examples)
        self.query_marker = np.zeros(self.beat_samples, dtype=np.float32)
        # A centered biphasic pulse is deliberately distinct from the real N filler beats.
        pulse = self.beat_samples // 2
        self.query_marker[pulse - 2:pulse + 3] = np.asarray([0.0, 1.5, 3.0, 1.5, 0.0], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.examples)

    def _read_window(self, record: int, sample: int) -> np.ndarray:
        if record not in self._signals:
            path = self.signal_dir / f"{record:03d}.npy"
            if not path.is_file():
                raise FileNotFoundError(path)
            self._signals[record] = np.load(path, mmap_mode="r", allow_pickle=False)
        return extract_centered_window(self._signals[record], sample, self.beat_samples)

    def __getitem__(self, index: int):
        key_class, key_index, filler_indices = self.examples[int(index)]
        key_record, key_sample = self.key_pools[key_class][key_index]
        segments = [self._read_window(int(key_record), int(key_sample))]
        for filler_index in filler_indices:
            record, sample = self.filler_pool[int(filler_index)]
            segments.append(self._read_window(int(record), int(sample)))
        segments.append(self.query_marker.copy())
        signal = np.concatenate(segments, axis=0)
        query_center = (self.distance + 1) * self.beat_samples + self.beat_samples // 2
        x = torch.from_numpy(signal.copy()).unsqueeze(0)
        y = torch.tensor(key_class, dtype=torch.long)
        metadata = {
            "center_sample": query_center,
            "distance_beats": self.distance,
            "key_record": int(key_record),
            "key_sample": int(key_sample),
            "key_subject_group": self.record_to_subject[int(key_record)],
        }
        return x, y, metadata

def build_probe_datasets(
    index_csv: str | Path, signal_dir: str | Path, distances=(2, 8, 32, 128, 512),
    examples_per_key: int = 64, seed: int = 0,
) -> dict[str, dict[int, RecallProbeDataset]]:
    """Create train, validation, and test datasets with disjoint patient pools."""
    result = {}
    for split_index, split in enumerate(("train", "validation", "test")):
        result[split] = {
            int(distance): RecallProbeDataset(
                index_csv, signal_dir, split, int(distance), examples_per_key,
                seed + 1009 * split_index + int(distance),
            )
            for distance in distances
        }
    return result
