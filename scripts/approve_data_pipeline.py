"""Review and approve the processed, patient-disjoint MIT-BIH data gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.labels import AAMI_CLASSES
from ecgstudy.data.splits import (
    assert_record_disjoint,
    assert_subject_disjoint,
    load_validation_records,
    resolve_mitbih_splits,
)
from ecgstudy.utils import (
    get_git_commit,
    load_yaml,
    sha256_file,
    utc_timestamp,
    write_json_atomic,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    reason = args.reason.strip()
    if len(reason) < 30:
        raise ValueError(
            "Record what you reviewed and why the split and class counts are acceptable "
            "(at least 30 characters)."
        )

    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    if protocol != "strict_subject":
        raise ValueError(
            "The primary experiment requires strict_subject. "
            "The canonical record split is a separately labelled sensitivity analysis."
        )
    data_cfg = config["data"]["mitbih"]
    expected = resolve_mitbih_splits(
        protocol,
        load_validation_records(data_cfg["validation_records_file"]),
    )
    root = Path(config["paths"]["processed_data"])
    index_path = root / f"mitbih_index_{protocol}.csv"
    manifest_path = root / f"manifest_{protocol}.json"
    signal_dir = root / "signals"
    for path in (index_path, manifest_path, signal_dir):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing processed data artifact: {path}. Run scripts/preprocess.py first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != protocol:
        raise ValueError("Preprocessing manifest does not use strict_subject.")
    if manifest.get("lead_name", "").strip().upper() != str(data_cfg["lead_name"]).strip().upper():
        raise ValueError("Processed ECG lead does not match the registered configuration.")
    if int(manifest.get("sampling_rate", -1)) != int(data_cfg["sampling_rate"]):
        raise ValueError("Processed ECG sampling rate does not match the configuration.")
    if manifest.get("normalization") != "per_record_zscore":
        raise ValueError("The registered per-record normalization is not recorded in the manifest.")
    if tuple(manifest.get("bandpass_hz", [])) != tuple(data_cfg["bandpass_hz"]):
        raise ValueError("Processed filter band does not match the registered configuration.")
    if int(manifest.get("filter_order", -1)) != int(data_cfg["filter_order"]):
        raise ValueError("Processed filter order does not match the registered configuration.")

    frame = pd.read_csv(index_path)
    required = {"record", "sample", "label", "split", "subject_group"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Processed index is missing fields: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Processed MIT-BIH index contains no target beats.")
    if not set(frame["label"].astype(str)).issubset(AAMI_CLASSES):
        raise ValueError("The processed index contains labels outside the AAMI classes.")
    if set(frame["record"].astype(int)) != set(expected.all_records):
        raise ValueError("The processed record set does not match the fixed split protocol.")
    if frame.duplicated(["record", "sample"]).any():
        raise ValueError("Duplicate record and annotation sample pairs were found.")

    expected_split = {}
    for name, records in (
        ("train", expected.train_records),
        ("validation", expected.validation_records),
        ("test", expected.test_records),
    ):
        for record in records:
            expected_split[int(record)] = name
    actual_record_splits = frame[["record", "split"]].drop_duplicates()
    for record, split_name in actual_record_splits.itertuples(index=False, name=None):
        if expected_split.get(int(record)) != str(split_name):
            raise ValueError(
                f"Record {record} is assigned to {split_name}, expected "
                f"{expected_split.get(int(record))}."
            )
    if frame["record"].isin([102, 104, 107, 217]).any():
        raise ValueError("A paced record that must be excluded is present in the index.")

    subject_splits = frame[["subject_group", "split"]].drop_duplicates()
    subject_counts = subject_splits.groupby("subject_group")["split"].nunique()
    overlaps = subject_counts[subject_counts > 1].index.tolist()
    if overlaps:
        raise ValueError(f"Patient groups occur in more than one split: {overlaps}")
    if set(frame.loc[frame["record"].isin([201, 202]), "split"].astype(str)) != {"train"}:
        raise ValueError("Records 201 and 202 must both remain on the development side.")
    if set(frame.loc[frame["record"].isin([201, 202]), "subject_group"].astype(str)) != {
        "subject_201_202"
    }:
        raise ValueError("Records 201 and 202 must share one subject group.")

    support = pd.crosstab(frame["split"], frame["label"]).reindex(
        index=["train", "validation", "test"],
        columns=AAMI_CLASSES,
        fill_value=0,
    )
    for required_class in ("S", "V", "F"):
        if int(support.loc["train", required_class]) <= 0:
            raise ValueError(f"Training split has no {required_class} beats.")
        if int(support.loc["validation", required_class]) <= 0:
            raise ValueError(f"Validation split has no {required_class} beats.")
    signal_checks = {}
    for record in expected.all_records:
        signal_path = signal_dir / f"{int(record):03d}.npy"
        if not signal_path.is_file():
            raise FileNotFoundError(f"Missing continuous signal cache: {signal_path}")
        signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        if signal.ndim != 1 or not np.isfinite(signal[:min(16, len(signal))]).all():
            raise ValueError(f"Invalid signal cache for record {record}.")
        signal_checks[str(record)] = int(signal.shape[0])

    output_path = Path(config["paths"]["results"]) / "gates" / "G1_data_approval.json"
    report = {
        "gate": "G1",
        "status": "approved_after_data_review",
        "review_reason": reason,
        "approved_at_utc": utc_timestamp(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "config_sha256": sha256_file(args.config),
        "protocol": protocol,
        "index_file": str(index_path),
        "index_sha256": sha256_file(index_path),
        "manifest_file": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "records": {
            "train": list(expected.train_records),
            "validation": list(expected.validation_records),
            "test": list(expected.test_records),
        },
        "record_counts": {
            "train": len(expected.train_records),
            "validation": len(expected.validation_records),
            "test": len(expected.test_records),
        },
        "beat_support": support.to_dict(),
        "total_target_beats": int(len(frame)),
        "subject_groups": int(frame["subject_group"].nunique()),
        "signal_samples": signal_checks,
        "test_labels_inspected_for_data_integrity": True,
        "test_data_used_for_model_selection": False,
    }
    write_json_atomic(output_path, report)
    print(json.dumps({
        "status": report["status"],
        "record_counts": report["record_counts"],
        "beat_support": report["beat_support"],
        "approval_file": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
