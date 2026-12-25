"""Prepare split isolated RR features with training only robust scaling."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ecgstudy.data.rr_features import (
    RR_FEATURE_NAMES,
    RRFeatureStandardizer,
    derive_rr_features,
)
from ecgstudy.utils import get_git_commit, load_yaml, sha256_file, utc_timestamp, write_json_atomic


SPLITS = ("train", "validation", "test")


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def prepare_rr_feature_artifacts(
    index_path: str | Path,
    output_dir: str | Path,
    sampling_rate_hz: int,
    protocol: str,
    history_beats: int = 5,
    config_sha256: str | None = None,
) -> dict:
    """Build RR feature tables for each isolated split using training fit only."""
    index_path = Path(index_path)
    output_dir = Path(output_dir)
    if not index_path.is_file():
        raise FileNotFoundError(f"Processed MIT BIH index is missing: {index_path}")

    split_frames: dict[str, pd.DataFrame] = {}
    raw_features: dict[str, object] = {}
    split_paths: dict[str, Path] = {}
    for split in SPLITS:
        split_path = index_path.with_name(
            f"{index_path.stem}_{split}{index_path.suffix}"
        )
        if not split_path.is_file():
            raise FileNotFoundError(f"Isolated {split} index is missing: {split_path}")
        frame = pd.read_csv(split_path)
        required = {"record", "sample", "label", "split", "subject_group"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{split} index is missing columns: {sorted(missing)}")
        if frame.empty or set(frame["split"].astype(str)) != {split}:
            raise ValueError(f"{split} index is empty or contains rows from another split.")
        split_frames[split] = frame
        split_paths[split] = split_path

        # Pass only record and sample identities. Annotation labels and symbols
        # never enter RR feature derivation or scaler fitting.
        positions_only = frame.loc[:, ["record", "sample"]].copy()
        raw_features[split] = derive_rr_features(
            annotation_index=positions_only,
            target_index=positions_only,
            sampling_rate_hz=sampling_rate_hz,
            history_beats=history_beats,
        )

    # Fit once on all training split annotation positions, before class filtering.
    standardizer = RRFeatureStandardizer().fit(raw_features["train"])
    artifacts = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        frame = split_frames[split]
        transformed = standardizer.transform(raw_features[split])
        if transformed.shape != (len(frame), len(RR_FEATURE_NAMES)):
            raise RuntimeError(f"RR feature shape mismatch in the {split} split.")
        table = frame.loc[:, ["record", "sample"]].copy().reset_index(drop=True)
        for column_index, name in enumerate(RR_FEATURE_NAMES):
            table[name] = transformed[:, column_index]
        target = output_dir / f"rr_features_{protocol}_{split}.csv"
        _atomic_csv(table, target)
        artifacts[split] = {
            "file": target.name,
            "rows": int(len(table)),
            "sha256": sha256_file(target),
            "split_index_file": split_paths[split].name,
            "split_index_sha256": sha256_file(split_paths[split]),
        }

    metadata = {
        "schema_version": 1,
        "protocol": str(protocol),
        "sampling_rate_hz": int(sampling_rate_hz),
        "history_beats": int(history_beats),
        "feature_names": list(RR_FEATURE_NAMES),
        "feature_semantics": {
            "source": "AAMI beat annotation positions only, including Q",
            "annotation_labels_used": False,
            "normalization_fit_split": "train",
            "normalization": "median and interquartile range per continuous feature",
            "future_rr": "following reference annotation interval; offline annotation assisted oracle, not causal or real time",
        },
        "standardizer": standardizer.to_dict(),
        "config_sha256": config_sha256,
        "git_commit": get_git_commit(),
        "created_at_utc": utc_timestamp(),
        "split_artifacts": artifacts,
    }
    metadata_path = output_dir / f"rr_feature_metadata_{protocol}.json"
    write_json_atomic(metadata_path, metadata)
    metadata["metadata_file"] = str(metadata_path)
    metadata["metadata_sha256"] = sha256_file(metadata_path)
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--history-beats", type=int, default=5)
    args = parser.parse_args()
    if args.history_beats < 1:
        raise ValueError("--history-beats must be positive.")

    config = load_yaml(args.config)
    data_cfg = config["data"]["mitbih"]
    protocol = str(config.get("protocol", "strict_subject"))
    processed_dir = Path(config["paths"]["processed_data"])
    index_path = processed_dir / f"mitbih_index_{protocol}.csv"
    output_dir = processed_dir / "rr_features"
    metadata = prepare_rr_feature_artifacts(
        index_path=index_path,
        output_dir=output_dir,
        sampling_rate_hz=int(data_cfg["sampling_rate"]),
        protocol=protocol,
        history_beats=args.history_beats,
        config_sha256=sha256_file(args.config),
    )
    print({
        "protocol": metadata["protocol"],
        "history_beats": metadata["history_beats"],
        "feature_names": metadata["feature_names"],
        "normalization_fit_split": metadata["feature_semantics"]["normalization_fit_split"],
        "split_rows": {
            split: item["rows"] for split, item in metadata["split_artifacts"].items()
        },
        "future_rr_mode": metadata["feature_semantics"]["future_rr"],
        "metadata_file": metadata["metadata_file"],
    })


if __name__ == "__main__":
    main()
