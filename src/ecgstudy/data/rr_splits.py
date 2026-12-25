"""Prepare split aligned RR features using training only scaling statistics."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.utils import get_git_commit, sha256_file, utc_timestamp, write_json_atomic

from ecgstudy.data.rr_features import (
    RR_FEATURE_NAMES,
    RRFeatureStandardizer,
    derive_rr_features,
)


@dataclass(frozen=True)
class RRFeatureSplitBundle:
    features: dict[str, np.ndarray]
    identities: dict[str, np.ndarray]
    metadata: dict


def prepare_rr_feature_splits(
    index_csv: str | Path,
    sampling_rate_hz: float = 360.0,
    include_classes: tuple[str, ...] | list[str] = ("N", "S", "V", "F"),
    history_beats: int = 5,
    split_names: tuple[str, ...] = ("train", "validation", "test"),
    require_subject_disjoint: bool = True,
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
    if full_index[["record", "sample", "label", "split", "subject_group"]].isna().any().any():
        raise ValueError("Combined annotation index contains missing identity or split values.")
    if (
        full_index["subject_group"].astype(str).str.strip().eq("").any()
        or full_index["subject_group"].astype(str).str.lower().eq("nan").any()
    ):
        raise ValueError("Combined annotation index contains empty subject identities.")
    record_subject_counts = full_index.groupby("record")["subject_group"].nunique()
    if (record_subject_counts > 1).any():
        bad_records = record_subject_counts[record_subject_counts > 1].index.tolist()
        raise ValueError(f"Records map to multiple subject groups: {bad_records[:10]}")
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
    target_identity_sha256: dict[str, str] = {}
    target_identities: dict[str, np.ndarray] = {}
    subject_groups_by_split: dict[str, set[str]] = {}
    identity_columns = ["record", "sample", "label", "subject_group"]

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
        if split_frame[["record", "sample", "label", "split", "subject_group"]].isna().any().any():
            raise ValueError(f"{split_path} contains missing identity or split values.")
        if split_frame[["record", "sample"]].duplicated().any():
            raise ValueError(f"{split_path} contains duplicate record and sample identities.")
        subject_groups_by_split[split] = set(
            split_frame["subject_group"].astype(str).str.strip().tolist()
        )
        expected_frame = (
            full_index.loc[
                full_index["split"].astype(str) == split, identity_columns
            ]
            .sort_values(["record", "sample"])
            .reset_index(drop=True)
        )
        observed_frame = (
            split_frame[identity_columns]
            .sort_values(["record", "sample"])
            .reset_index(drop=True)
        )
        if not expected_frame.equals(observed_frame):
            raise ValueError(
                f"{split_path} is not an exact identity preserving subset of the combined annotation index."
            )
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
        identity_values = target_frame[["record", "sample"]].to_numpy(
            dtype=np.int64, copy=True
        )
        target_identities[split] = identity_values
        target_identity_sha256[split] = sha256(identity_values.tobytes()).hexdigest()

    if require_subject_disjoint:
        split_names_present = sorted(subject_groups_by_split)
        for first_index, first_split in enumerate(split_names_present):
            for second_split in split_names_present[first_index + 1 :]:
                overlap = (
                    subject_groups_by_split[first_split]
                    & subject_groups_by_split[second_split]
                )
                if overlap:
                    raise ValueError(
                        "Strict subject split leakage detected in RR preparation: "
                        f"{first_split} and {second_split} share subjects "
                        f"{sorted(overlap)[:10]}."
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
        "feature_semantics": {
            "source": "complete AAMI annotation index, record and sample timestamps only",
            "annotation_labels_used_as_feature_values": False,
            "q_annotations_used_as_timing_landmarks": True,
            "normalization_fit_split": "train",
            "normalization_fit_classes": list(classes),
            "normalization": "training only median and interquartile range per continuous feature",
            "following_rr": "future reference annotation; oracle, offline and annotation assisted",
        },
        "scaler_fit_split": "train",
        "require_subject_disjoint": bool(require_subject_disjoint),
        "subject_group_counts": {
            split: int(len(groups))
            for split, groups in subject_groups_by_split.items()
        },
        "target_counts": target_counts,
        "target_identity_sha256": target_identity_sha256,
        "q_annotation_count_in_combined_index": int(
            (full_index["label"].astype(str) == "Q").sum()
        ),
        "scaler": scaler.to_dict(),
    }
    return RRFeatureSplitBundle(
        features=transformed,
        identities=target_identities,
        metadata=metadata,
    )


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def prepare_rr_feature_artifacts(
    index_path: str | Path,
    output_dir: str | Path,
    sampling_rate_hz: float = 360.0,
    protocol: str = "strict_subject",
    history_beats: int = 5,
    include_classes: tuple[str, ...] | list[str] = AAMI_MACRO_CLASSES,
    config_sha256: str | None = None,
    require_subject_disjoint: bool = True,
) -> dict:
    """Save identity keyed target features and their training fitted scaler."""
    index_path = Path(index_path)
    output_dir = Path(output_dir)
    bundle = prepare_rr_feature_splits(
        index_csv=index_path,
        sampling_rate_hz=sampling_rate_hz,
        include_classes=include_classes,
        history_beats=history_beats,
        require_subject_disjoint=require_subject_disjoint,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    split_artifacts = {}
    for split in ("train", "validation", "test"):
        identities = bundle.identities[split]
        values = bundle.features[split]
        table = pd.DataFrame(identities, columns=["record", "sample"])
        for column_index, feature_name in enumerate(RR_FEATURE_NAMES):
            table[feature_name] = values[:, column_index]
        target_path = output_dir / f"rr_features_{protocol}_{split}.csv"
        _atomic_csv(table, target_path)
        split_index_path = index_path.with_name(
            f"{index_path.stem}_{split}{index_path.suffix}"
        )
        split_artifacts[split] = {
            "file": target_path.name,
            "rows": int(len(table)),
            "sha256": sha256_file(target_path),
            "split_index_file": split_index_path.name,
            "split_index_sha256": sha256_file(split_index_path),
        }

    metadata = {
        **bundle.metadata,
        "schema_version": 2,
        "protocol": str(protocol),
        "config_sha256": config_sha256,
        "combined_index_sha256": sha256_file(index_path),
        "git_commit": get_git_commit(),
        "created_at_utc": utc_timestamp(),
        "split_artifacts": split_artifacts,
    }
    metadata_path = output_dir / f"rr_feature_metadata_{protocol}.json"
    write_json_atomic(metadata_path, metadata)
    metadata["metadata_file"] = str(metadata_path)
    metadata["metadata_sha256"] = sha256_file(metadata_path)
    return metadata
