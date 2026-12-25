"""Map-style datasets for MIT-BIH beat windows and balanced epoch sampling."""
from __future__ import annotations
from pathlib import Path
from typing import Iterator
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from ecgstudy.data.labels import AAMI_CLASSES
from ecgstudy.data.rr_features import RR_FEATURE_NAMES
from ecgstudy.data.windows import extract_centered_window

LABEL_TO_ID = {label: index for index, label in enumerate(AAMI_CLASSES)}

class MITBIHWindowDataset(Dataset):
    """Lazily slice windows from cached continuous recordings."""
    def __init__(
        self, index_csv: str | Path, signal_dir: str | Path, split: str,
        window_seconds: float, sampling_rate: int = 360,
        include_classes: tuple[str, ...] | list[str] | None = None,
        rr_features: np.ndarray | None = None,
        rr_feature_csv: str | Path | None = None,
        rr_feature_identities: np.ndarray | None = None,
        include_waveform: bool = True,
    ):
        index_path = Path(index_csv)
        split_path = index_path.with_name(
            f"{index_path.stem}_{split}{index_path.suffix}"
        )
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Split isolated index is missing: {split_path}. "
                "Rerun scripts/preprocess.py to create train, validation, and test indexes."
            )
        split_frame = pd.read_csv(split_path)
        required = {"record", "sample", "label", "split", "subject_group"}
        missing = required - set(split_frame.columns)
        if missing:
            raise ValueError(f"Index is missing columns: {sorted(missing)}")
        if set(split_frame["split"].astype(str)) != {split}:
            raise ValueError(
                f"Split isolated index {split_path} contains rows outside {split!r}."
            )
        if split_frame.empty:
            raise ValueError(f"No indexed beats for split {split!r}")
        if split_frame[["record", "sample"]].duplicated().any():
            raise ValueError(
                f"Split index {split_path} contains duplicate record and sample identities."
            )
        unknown = set(split_frame["label"]) - set(LABEL_TO_ID)
        if unknown:
            raise ValueError(f"Unknown AAMI labels: {sorted(unknown)}")
        requested = tuple(AAMI_CLASSES if include_classes is None else include_classes)
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("include_classes must contain unique, non-empty class names")
        if not set(requested).issubset(AAMI_CLASSES):
            raise ValueError(f"include_classes contains unknown AAMI classes: {requested}")
        self.class_names = requested
        self.label_to_id = {name: index for index, name in enumerate(requested)}
        excluded = split_frame.loc[~split_frame["label"].isin(requested), "label"]
        self.excluded_class_support = {
            name: int((excluded == name).sum()) for name in AAMI_CLASSES if name not in requested
        }
        self.split_class_support = {
            name: int((split_frame["label"] == name).sum()) for name in AAMI_CLASSES
        }
        selected_mask = split_frame["label"].isin(requested).to_numpy(dtype=bool)
        self.frame = split_frame.loc[selected_mask].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(
                f"No beats remain in split {split!r} after filtering to {requested}"
            )
        if rr_features is not None and rr_feature_csv is not None:
            raise ValueError("Provide RR features as an array or a CSV table, not both.")
        if rr_features is not None and rr_feature_identities is None:
            raise ValueError(
                "RR feature identities are required whenever in memory RR arrays are supplied."
            )
        if rr_feature_identities is not None and rr_features is None:
            raise ValueError(
                "RR feature identities can only be supplied together with in memory RR arrays."
            )
        if rr_feature_csv is not None and rr_feature_identities is not None:
            raise ValueError(
                "Do not provide in memory RR identities when a keyed RR CSV table is used."
            )
        self.rr_feature_path = Path(rr_feature_csv) if rr_feature_csv is not None else None
        self.rr_feature_dim = 0
        self._rr_features: np.ndarray | None = None
        if self.rr_feature_path is not None:
            if not self.rr_feature_path.is_file():
                raise FileNotFoundError(
                    f"RR feature table is missing: {self.rr_feature_path}. "
                    "Run scripts/prepare_rr_features.py before constructing an RR dataset."
                )
            rr_frame = pd.read_csv(self.rr_feature_path)
            required_rr = {"record", "sample", *RR_FEATURE_NAMES}
            missing_rr = required_rr - set(rr_frame.columns)
            if missing_rr:
                raise ValueError(f"RR feature table is missing columns: {sorted(missing_rr)}")
            if rr_frame[["record", "sample"]].duplicated().any():
                raise ValueError("RR feature table contains duplicate record and sample keys.")
            target_keys = set(
                map(
                    tuple,
                    self.frame[["record", "sample"]].astype(np.int64).to_numpy().tolist(),
                )
            )
            feature_keys = set(
                map(
                    tuple,
                    rr_frame[["record", "sample"]].astype(np.int64).to_numpy().tolist(),
                )
            )
            if target_keys != feature_keys:
                missing_keys = sorted(target_keys - feature_keys)[:5]
                extra_keys = sorted(feature_keys - target_keys)[:5]
                raise ValueError(
                    "RR feature identity coverage differs from the filtered target index. "
                    f"Missing keys: {missing_keys}; extra keys: {extra_keys}."
                )
            rr_indexed = rr_frame.set_index(["record", "sample"])
            target_index = pd.MultiIndex.from_frame(
                self.frame[["record", "sample"]].astype(np.int64)
            )
            aligned = rr_indexed.reindex(target_index)
            values = aligned.loc[:, list(RR_FEATURE_NAMES)].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("RR feature table contains non-finite aligned features.")
            if not np.isin(values[:, -3:], (0.0, 1.0)).all():
                raise ValueError("RR feature missingness masks must contain only zero or one.")
            self._rr_features = np.ascontiguousarray(values)
        elif rr_features is not None:
            values = np.asarray(rr_features, dtype=np.float32)
            identities = np.asarray(rr_feature_identities)
            expected_identities = self.frame[["record", "sample"]].to_numpy(
                dtype=np.int64, copy=True
            )
            if values.shape != (len(self.frame), len(RR_FEATURE_NAMES)):
                raise ValueError(
                    "RR features must have one row per filtered dataset example, "
                    "with nine values in each row; "
                    f"received {values.shape} for {len(self.frame)} examples."
                )
            if identities.shape != expected_identities.shape or identities.dtype.kind not in "iu":
                raise ValueError(
                    "RR feature identities must be integer record and sample keys "
                    "with one row per filtered dataset example."
                )
            identities = identities.astype(np.int64, copy=False)
            if not np.array_equal(identities, expected_identities):
                raise ValueError(
                    "RR feature identities must exactly match dataset record and sample order."
                )
            if np.unique(identities, axis=0).shape[0] != len(identities):
                raise ValueError("RR feature identities contain duplicate record and sample keys.")
            if not np.isfinite(values).all():
                raise ValueError("RR features must be finite.")
            if not np.isin(values[:, -3:], (0.0, 1.0)).all():
                raise ValueError("RR feature missingness masks must contain only zero or one.")
            self._rr_features = np.ascontiguousarray(values)
        if self._rr_features is not None:
            self.rr_feature_dim = len(RR_FEATURE_NAMES)
        self.include_waveform = bool(include_waveform)
        if not self.include_waveform and self._rr_features is None:
            raise ValueError("Waveform disabled dataset mode requires RR features.")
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
        if self.include_waveform:
            window = extract_centered_window(self._signal(record), sample, self.length_samples)
            x = torch.from_numpy(np.array(window, dtype=np.float32, copy=True)).unsqueeze(0)
        else:
            # Empty waveform placeholder keeps the shared Trainer batch contract.
            # The RR only model must not read, transfer or process waveform samples.
            x = torch.empty((0,), dtype=torch.float32)
        y = torch.tensor(self.label_to_id[str(row.label)], dtype=torch.long)
        metadata = {
            "record": record,
            "sample": sample,
            "subject_group": str(row.subject_group),
            "label": str(row.label),
            "waveform_loaded": self.include_waveform,
        }
        if self._rr_features is not None:
            metadata["rr_features"] = torch.from_numpy(self._rr_features[int(index)].copy())
        return x, y, metadata

    @property
    def labels(self) -> np.ndarray:
        return self.frame["label"].map(self.label_to_id).to_numpy(dtype=np.int64)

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
