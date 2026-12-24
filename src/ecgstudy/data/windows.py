"""MIT-BIH continuous-record filtering and R-peak-centered indexing."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from ecgstudy.data.labels import AAMI_CLASSES, aami_label
from ecgstudy.data.splits import MITBIHSplit, split_name_by_record, subject_group
from ecgstudy.utils import get_git_commit, sha256_file, utc_timestamp

def bandpass_record(
    signal: np.ndarray, sampling_rate: int = 360, low_hz: float = 0.5,
    high_hz: float = 40.0, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth filter a complete continuous record."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"Expected a one-dimensional ECG lead, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("ECG signal contains NaN or infinite values")
    nyquist = sampling_rate / 2.0
    if not (0.0 < low_hz < high_hz < nyquist):
        raise ValueError("Require 0 < low_hz < high_hz < Nyquist")
    if values.size < max(32, 3 * (2 * order + 1)):
        raise ValueError("Record is too short for stable zero-phase filtering")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=sampling_rate, output="sos")
    return sosfiltfilt(sos, values).astype(np.float32, copy=False)

def zscore_record(signal: np.ndarray, epsilon: float = 1e-8) -> tuple[np.ndarray, float, float]:
    """Standardize one complete record and return its mean and standard deviation."""
    values = np.asarray(signal, dtype=np.float32)
    mean, std = float(values.mean(dtype=np.float64)), float(values.std(dtype=np.float64))
    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("Cannot normalize a non-finite record")
    safe_std = std if std >= epsilon else 1.0
    return ((values - mean) / safe_std).astype(np.float32, copy=False), mean, safe_std

def extract_centered_window(signal: np.ndarray, center_sample: int, length_samples: int) -> np.ndarray:
    """Extract a fixed-length window with edge padding and the R sample at index L//2."""
    values = np.asarray(signal)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if length_samples <= 0:
        raise ValueError("length_samples must be positive")
    if not 0 <= center_sample < len(values):
        raise ValueError("center_sample is outside the signal")
    start = int(center_sample) - int(length_samples) // 2
    end = start + int(length_samples)
    left_pad, right_pad = max(0, -start), max(0, end - len(values))
    window = values[max(0, start):min(len(values), end)]
    if left_pad or right_pad:
        window = np.pad(window, (left_pad, right_pad), mode="edge")
    if window.shape[0] != length_samples:
        raise AssertionError(f"Window length mismatch: expected {length_samples}, got {len(window)}")
    return np.asarray(window, dtype=np.float32)

def _read_record(record_path: Path, lead_name: str):
    try:
        import wfdb
    except ImportError as exc:
        raise RuntimeError("wfdb is required to read MIT-BIH records") from exc
    record = wfdb.rdrecord(str(record_path))
    names = [str(name).strip().upper() for name in record.sig_name]
    requested = lead_name.strip().upper()
    if requested not in names:
        raise ValueError(
            f"Record {record_path.name} lacks lead {lead_name!r}; available: {record.sig_name}"
        )
    index = names.index(requested)
    raw = record.p_signal if record.p_signal is not None else record.d_signal
    signal = np.asarray(raw[:, index], dtype=np.float32)
    annotation = wfdb.rdann(str(record_path), "atr")
    samples = [int(x) for x in annotation.sample]
    symbols = [str(x) for x in annotation.symbol]
    if len(samples) != len(symbols):
        raise ValueError(f"Annotation count mismatch in record {record_path.name}")
    return signal, samples, symbols

def preprocess_mitbih(
    raw_dir: str | Path, output_dir: str | Path, split: MITBIHSplit,
    lead_name: str = "MLII", sampling_rate: int = 360,
    bandpass_hz: tuple[float, float] = (0.5, 40.0), filter_order: int = 4
) -> pd.DataFrame:
    """Filter and normalize each continuous record, then create a beat-level index."""
    raw_root, out_root = Path(raw_dir), Path(output_dir)
    signal_dir = out_root / "signals"
    signal_dir.mkdir(parents=True, exist_ok=True)
    assignments = split_name_by_record(split)
    rows: list[dict[str, Any]] = []
    record_metadata: dict[str, dict[str, Any]] = {}
    raw_file_sha256: dict[str, dict[str, str]] = {}

    for record_id in sorted(assignments):
        name = f"{record_id:03d}"
        source_files = {extension: raw_root / f"{name}.{extension}" for extension in ("hea", "dat", "atr")}
        missing_sources = [str(path) for path in source_files.values() if not path.is_file()]
        if missing_sources:
            raise FileNotFoundError(
                f"Missing raw MIT-BIH source files for record {name}: {missing_sources}"
            )
        raw_file_sha256[name] = {
            extension: sha256_file(path) for extension, path in source_files.items()
        }
        signal, samples, symbols = _read_record(raw_root / name, lead_name)
        filtered = bandpass_record(signal, sampling_rate, bandpass_hz[0], bandpass_hz[1], filter_order)
        normalized, mean, std = zscore_record(filtered)
        np.save(signal_dir / f"{name}.npy", normalized, allow_pickle=False)
        record_metadata[name] = {
            "record": record_id, "samples": int(len(signal)), "normalization_mean": mean,
            "normalization_std": std, "lead_name": lead_name, "split": assignments[record_id],
            "subject_group": subject_group(record_id),
        }
        for sample, symbol in zip(samples, symbols, strict=True):
            label = aami_label(symbol)
            if label is None:
                continue
            if sample < 0 or sample >= len(normalized):
                raise ValueError(f"Annotation sample {sample} outside record {name}")
            rows.append({
                "record": record_id, "sample": sample, "symbol": symbol, "label": label,
                "split": assignments[record_id], "subject_group": subject_group(record_id),
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No target beat annotations were indexed")
    if not set(frame["label"]).issubset(AAMI_CLASSES):
        raise AssertionError("Unexpected class label in preprocessed index")
    frame = frame.sort_values(["record", "sample"], kind="stable").reset_index(drop=True)
    index_path = out_root / f"mitbih_index_{split.protocol}.csv"
    frame.to_csv(index_path, index=False)
    split_index_files = {}
    split_index_sha256 = {}
    for split_name in ("train", "validation", "test"):
        split_path = index_path.with_name(
            f"{index_path.stem}_{split_name}{index_path.suffix}"
        )
        split_frame = frame.loc[frame["split"] == split_name].reset_index(drop=True)
        if split_frame.empty:
            raise RuntimeError(f"Processed {split_name} index is empty.")
        split_frame.to_csv(split_path, index=False)
        split_index_files[split_name] = split_path.name
        split_index_sha256[split_name] = sha256_file(split_path)
    class_support = frame.groupby(["split", "label"]).size().unstack(fill_value=0)
    class_support = class_support.reindex(columns=AAMI_CLASSES, fill_value=0)
    manifest = {
        "created_at_utc": utc_timestamp(), "git_commit": get_git_commit(),
        "protocol": split.protocol, "lead_name": lead_name, "sampling_rate": sampling_rate,
        "bandpass_hz": list(bandpass_hz), "filter_order": filter_order,
        "normalization": "per_record_zscore", "window_lengths_are_sliced_lazily": True,
        "record_metadata": record_metadata, "raw_file_sha256": raw_file_sha256,
        "class_support": class_support.to_dict(),
        "index_file": index_path.name,
        "split_index_files": split_index_files,
        "split_index_sha256": split_index_sha256,
    }
    (out_root / f"manifest_{split.protocol}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    required = {"S", "V", "F"}
    present = set(frame.loc[frame["split"] == "validation", "label"])
    missing = required - present
    if missing:
        raise RuntimeError(
            "Fixed validation records lack abnormal classes: "
            f"{sorted(missing)}. Stop before training and amend the protocol explicitly."
        )
    return frame
