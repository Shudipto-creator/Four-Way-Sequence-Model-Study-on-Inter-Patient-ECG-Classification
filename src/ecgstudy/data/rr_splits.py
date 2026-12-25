"""Prepare split aligned RR features using training only scaling statistics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.rr_features import (
    RR_FEATURE_NAMES,
    RRFeatureStandardizer,
    derive_rr_features,
)


@dataclass(frozen=True)
class RRFeatureSplitBundle:
    features: dict[str, np.ndarray]
    metadata: dict


def prepare_rr_feature_splits(
    index_csv: str | Path,
    sampling_rate_hz: float = 360.0,
    include_classes: tuple[str, ...] | list[str] = ("N", "S", "V", "F"),
    history_beats: int = 5,
    split_names: tuple[str, ...] = ("train", "validation", "test"),
) -> RRFeatureSplitBundle:
    """Build aligned split features from all record annotations.

    The complete index is used only for record and sample timestamps, so Q
    annotations remain timing landmarks even though Q is excluded from target
    examples. The standardizer is fitted on train targets only, then frozen
    for validation and test transforms.
    """
    base_path = Path(index_csv)
    full_index = pd.read_csv(base_path)
    required = {"record", "sample", "label", "split", "subject_group"}
    missing = required - set(full_index.columns)
    if missing:
        raise ValueError(f"Combined annotation index is missing fields: {sorted(missing)}")
    classes = tuple(include_classes)
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("include_classes must contain unique class names.")
    names = tuple(split_names)
    if "train" not in names or len(names) != len(set(names)):
        raise ValueError("split_names must include train exactly once and contain no duplicates.")
    if any(name not in {"train", "validation", "test"} for name in names):
        raise ValueError("split_names may contain only train, validation and test.")

    raw_features: dict[str, np.ndarray] = {}
    target_counts: dict[str, int] = {}
    target_identities: dict[str, list[list[int]]] = {}

    for split in names:
        split_path = base_path.with_name(
            f"{base_path.stem}_{split}{base_path.suffix}"
        )
        if not split_path.is_file():
            raise FileNotFoundError(f"Split isolated index is missing: {split_path}")
        split_frame = pd.read_csv(split_path)
        if not required.issubset(split_frame.columns):
            raise ValueError(f"{split_path} is missing required annotation fields.")
        if split_frame.empty or set(split_frame["split"].astype(str)) != {split}:
            raise ValueError(f"{split_path} must contain only non-empty {split!r} rows.")
        target_frame = (
            split_frame.loc[split_frame["label"].isin(classes), ["record", "sample"]]
            .reset_index(drop=True)
        )
        if target_frame.empty:
            raise ValueError(f"No target beats remain in the {split!r} RR feature split.")
        raw_features[split] = derive_rr_features(
            full_index[["record", "sample"]],
            target_frame,
            sampling_rate_hz=sampling_rate_hz,
            history_beats=history_beats,
        )
        target_counts[split] = int(len(target_frame))
        target_identities[split] = (
            target_frame[["record", "sample"]].astype(int).values.tolist()
        )

    scaler = RRFeatureStandardizer().fit(raw_features["train"])
    transformed = {
        split: scaler.transform(values)
        for split, values in raw_features.items()
    }
    metadata = {
        "feature_names": list(RR_FEATURE_NAMES),
        "sampling_rate_hz": float(sampling_rate_hz),
        "history_beats": int(history_beats),
        "target_classes": list(classes),
        "annotation_source": "complete AAMI annotation index, timestamps only",
        "q_annotations_used_as_timing_landmarks": True,
        "annotation_symbols_or_labels_used_as_features": False,
        "uses_following_rr": True,
        "causal": False,
        "deployment_status": "oracle, offline, annotation assisted",
        "scaler_fit_split": "train",
        "target_counts": target_counts,
        "target_identities": target_identities,
        "scaler": scaler.to_dict(),
    }
    return RRFeatureSplitBundle(features=transformed, metadata=metadata)
