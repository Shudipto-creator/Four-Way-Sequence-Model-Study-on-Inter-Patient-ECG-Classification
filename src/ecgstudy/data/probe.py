"""Synthetic exact-recall probe built from patient-separated real MIT-BIH beats.

Each sequence has one KEY patient and one distinct N-only filler donor patient.
Filler annotations are unique within each individual sequence and may be reused across sequences. The donor patient ID is retained for two-way clustered inference.
The probe is diagnostic only and is not a clinical task.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ecgstudy.data.windows import extract_centered_window


class RecallProbeDataset(Dataset):
    """KEY + N-only filler from a second subject + fixed QUERY marker."""
    def __init__(
        self,
        index_csv: str | Path,
        signal_dir: str | Path,
        split: str,
        distance_beats: int,
        examples_per_key: int = 64,
        seed: int = 0,
        beat_samples: int = 288,
        sampling_rate: int = 360,
    ):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        if distance_beats < 1 or examples_per_key < 1:
            raise ValueError("distance_beats and examples_per_key must be positive")
        index_path = Path(index_csv)
        split_path = index_path.with_name(
            f"{index_path.stem}_{split}{index_path.suffix}"
        )
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Split isolated probe index is missing: {split_path}. "
                "Rerun scripts/preprocess.py."
            )
        self.index = pd.read_csv(split_path)
        required = {"record", "sample", "label", "split", "subject_group"}
        missing = required - set(self.index.columns)
        if missing:
            raise ValueError(f"Index CSV lacks fields: {sorted(missing)}")
        if set(self.index["split"].astype(str)) != {split}:
            raise ValueError(
                f"Probe index {split_path} contains rows outside {split!r}."
            )
        self.index = self.index.reset_index(drop=True)
        if self.index.empty:
            raise ValueError(f"No indexed beats exist for split {split!r}")
        self.record_to_subject = (
            self.index[["record", "subject_group"]]
            .drop_duplicates("record")
            .set_index("record")["subject_group"]
            .astype(str)
            .to_dict()
        )
        self.signal_dir = Path(signal_dir)
        self.distance = int(distance_beats)
        self.beat_samples = int(beat_samples)
        self.sampling_rate = int(sampling_rate)
        if self.beat_samples != 288 or self.sampling_rate != 360:
            raise ValueError(
                "The registered probe uses 288 samples per beat at 360 Hz."
            )
        self._signals: dict[int, np.ndarray] = {}
        rng = np.random.default_rng(seed)

        self.key_pools = {}
        for key_class, label in ((0, "N"), (1, "V")):
            selected = self.index.loc[
                self.index["label"] == label, ["record", "sample"]
            ].copy()
            if selected.empty:
                raise ValueError(f"Split {split!r} has no {label} key prototypes")
            selected["subject_group"] = selected["record"].map(self.record_to_subject)
            self.key_pools[key_class] = selected[
                ["record", "sample", "subject_group"]
            ].to_numpy()

        filler_frame = self.index.loc[
            self.index["label"] == "N", ["record", "sample"]
        ].copy()
        if filler_frame.empty:
            raise ValueError(f"Split {split!r} has no N-class filler beats")
        filler_frame["subject_group"] = filler_frame["record"].map(
            self.record_to_subject
        )
        self.filler_pools = {
            str(group): group_frame[["record", "sample"]].to_numpy(dtype=np.int64)
            for group, group_frame in filler_frame.groupby("subject_group")
        }
        if len(self.filler_pools) < 2:
            raise ValueError(
                "At least two independent subjects with N-class beats are required "
                "to keep the KEY and filler patients separate."
            )

        self.examples = []
        for key_class, key_pool in self.key_pools.items():
            selected_keys = rng.choice(
                len(key_pool),
                size=examples_per_key,
                replace=len(key_pool) < examples_per_key,
            )
            for key_index in selected_keys:
                key_record, key_sample, key_subject = key_pool[int(key_index)]
                eligible = [
                    group
                    for group, pool in self.filler_pools.items()
                    if group != str(key_subject) and len(pool) >= self.distance
                ]
                if not eligible:
                    available = {
                        group: int(len(pool))
                        for group, pool in self.filler_pools.items()
                    }
                    raise ValueError(
                        f"No separate N-only donor has {self.distance} unique beats "
                        f"for this sequence. Available by patient: {available}. "
                        "Reduce the requested distance or revise the split protocol."
                    )
                donor = str(rng.choice(eligible))
                donor_pool = self.filler_pools[donor]
                chosen = rng.choice(
                    len(donor_pool), size=self.distance, replace=False
                )
                # Reuse across sequences is allowed and represented by donor patient IDs.
                # Within one sequence, every filler annotation is distinct.
                filler = donor_pool[chosen].copy()
                self.examples.append((
                    int(key_class),
                    int(key_record),
                    int(key_sample),
                    str(key_subject),
                    donor,
                    filler,
                ))
        rng.shuffle(self.examples)

        self.query_marker = np.zeros(self.beat_samples, dtype=np.float32)
        pulse = self.beat_samples // 2
        self.query_marker[pulse - 2:pulse + 3] = np.asarray(
            [0.0, 1.5, 3.0, 1.5, 0.0], dtype=np.float32
        )

    def __len__(self) -> int:
        return len(self.examples)

    def _read_window(self, record: int, sample: int) -> np.ndarray:
        if record not in self._signals:
            path = self.signal_dir / f"{record:03d}.npy"
            if not path.is_file():
                raise FileNotFoundError(path)
            self._signals[record] = np.load(
                path, mmap_mode="r", allow_pickle=False
            )
        return extract_centered_window(
            self._signals[record], sample, self.beat_samples
        )

    def __getitem__(self, index: int):
        (
            key_class,
            key_record,
            key_sample,
            key_subject,
            filler_subject,
            filler_beats,
        ) = self.examples[int(index)]
        segments = [self._read_window(key_record, key_sample)]
        for record, sample in filler_beats:
            segments.append(self._read_window(int(record), int(sample)))
        segments.append(self.query_marker.copy())
        signal = np.concatenate(segments, axis=0)
        query_center = (self.distance + 1) * self.beat_samples + self.beat_samples // 2
        x = torch.from_numpy(signal.copy()).unsqueeze(0)
        y = torch.tensor(key_class, dtype=torch.long)
        metadata = {
            "center_sample": query_center,
            "distance_beats": self.distance,
            "key_record": key_record,
            "key_sample": key_sample,
            "key_subject_group": key_subject,
            "filler_subject_group": filler_subject,
            "filler_records": np.asarray(
                [int(record) for record, _sample in filler_beats], dtype=np.int64
            ),
            "filler_samples": np.asarray(
                [int(sample) for _record, sample in filler_beats], dtype=np.int64
            ),
        }
        return x, y, metadata


def build_probe_datasets(
    index_csv: str | Path,
    signal_dir: str | Path,
    distances=(2, 8, 32, 128, 512),
    examples_per_key: int = 64,
    seed: int = 0,
) -> dict[str, dict[int, RecallProbeDataset]]:
    """Create patient-disjoint train, validation, and test probe datasets."""
    result = {}
    for split_index, split in enumerate(("train", "validation", "test")):
        result[split] = {
            int(distance): RecallProbeDataset(
                index_csv,
                signal_dir,
                split,
                int(distance),
                examples_per_key,
                seed + 1009 * split_index + int(distance),
            )
            for distance in distances
        }
    return result
