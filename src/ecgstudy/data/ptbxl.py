"""PTB-XL multi-label dataset loader with the official fold convention."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from ecgstudy.data.labels import PTBXL_SUPERCLASSES, ptbxl_superclass_targets

class PTBXLDataset(Dataset):
    """Read one PTB-XL WFDB record at a time to avoid loading the full corpus."""
    def __init__(
        self, data_root: str | Path, split: str, sampling_rate: int = 100,
        likelihood_threshold: float = 0.0,
    ):
        self.root = Path(data_root)
        if sampling_rate not in (100, 500):
            raise ValueError("PTB-XL sampling_rate must be 100 or 500")
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test")
        database_csv = self.root / "ptbxl_database.csv"
        statements_csv = self.root / "scp_statements.csv"
        if not database_csv.exists() or not statements_csv.exists():
            raise FileNotFoundError("PTB-XL metadata files were not found in data_root")
        metadata = pd.read_csv(database_csv, index_col="ecg_id")
        statements = pd.read_csv(statements_csv, index_col=0)
        folds = metadata["strat_fold"].astype(int)
        if split == "train":
            selected = metadata.loc[folds.isin(range(1, 9))]
        elif split == "validation":
            selected = metadata.loc[folds == 9]
        else:
            selected = metadata.loc[folds == 10]
        if selected.empty:
            raise ValueError(f"No PTB-XL records for split {split}")
        filename_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
        self.paths = selected[filename_col].astype(str).tolist()
        self.targets = np.stack([
            ptbxl_superclass_targets(
                value, statements, likelihood_threshold=likelihood_threshold
            )
            for value in selected["scp_codes"].tolist()
        ])
        self.ecg_ids = selected.index.to_numpy(dtype=np.int64)
        self.sampling_rate = sampling_rate
        self.classes = PTBXL_SUPERCLASSES

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        try:
            import wfdb
        except ImportError as exc:
            raise RuntimeError("wfdb is required to load PTB-XL waveform files") from exc
        record_path = self.root / self.paths[int(index)]
        signal, _ = wfdb.rdsamp(str(record_path))
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim != 2 or signal.shape[1] != 12:
            raise ValueError(f"Expected 12-lead PTB-XL signal, got {signal.shape}")
        # The two official resolutions are used as released; no duration change is implied.
        if self.sampling_rate == 100 and signal.shape[0] != 1000:
            signal = resample_poly(signal, up=1, down=5, axis=0).astype(np.float32)
        if self.sampling_rate == 500 and signal.shape[0] != 5000:
            raise ValueError(f"Unexpected 500 Hz record length: {signal.shape[0]}")
        mean = signal.mean(axis=0, keepdims=True)
        std = signal.std(axis=0, keepdims=True)
        signal = (signal - mean) / np.maximum(std, 1e-6)
        x = torch.from_numpy(signal.T.copy())
        y = torch.from_numpy(self.targets[int(index)].copy())
        return x, y, {"ecg_id": int(self.ecg_ids[int(index)])}
