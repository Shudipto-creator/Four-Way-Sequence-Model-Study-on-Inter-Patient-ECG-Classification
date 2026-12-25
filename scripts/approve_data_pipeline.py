"""Review and approve the processed, patient-disjoint MIT-BIH data gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.labels import AAMI_CLASSES, aami_label
from ecgstudy.data.splits import (
    assert_record_disjoint,
    assert_subject_disjoint,
    load_validation_records,
    resolve_mitbih_splits,
    subject_group,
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
    primary_classes = tuple(data_cfg["primary_classes"])
    if primary_classes != ("N", "S", "V", "F"):
        raise ValueError("The primary MIT-BIH classes must be ordered N, S, V, F.")
    if set(data_cfg.get("excluded_from_primary_task", [])) != {"Q"}:
        raise ValueError("Q must be explicitly recorded as excluded from the primary task.")
    expected = resolve_mitbih_splits(
        protocol,
        load_validation_records(data_cfg["validation_records_file"]),
    )
    root = Path(config["paths"]["processed_data"])
    raw_root = Path(config["paths"]["raw_data"]) / "mitbih"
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
    if manifest.get("index_file") != index_path.name:
        raise ValueError("Manifest index filename does not match the selected index.")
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
    required = {"record", "sample", "symbol", "label", "split", "subject_group"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Processed index is missing fields: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Processed MIT-BIH index contains no target beats.")
    if not set(frame["label"].astype(str)).issubset(AAMI_CLASSES):
        raise ValueError("The processed index contains labels outside the AAMI classes.")
    mapped_labels = frame["symbol"].astype(str).map(aami_label)
    if mapped_labels.isna().any() or not np.array_equal(
        mapped_labels.to_numpy(dtype=str), frame["label"].astype(str).to_numpy()
    ):
        raise ValueError("AAMI labels do not match the original annotation symbols.")
    expected_subjects = frame["record"].astype(int).map(subject_group).astype(str)
    if not np.array_equal(
        expected_subjects.to_numpy(), frame["subject_group"].astype(str).to_numpy()
    ):
        raise ValueError("Subject group IDs do not match the registered record mapping.")
    if set(frame["record"].astype(int)) != set(expected.all_records):
        raise ValueError("The processed record set does not match the fixed split protocol.")
    if frame.duplicated(["record", "sample"]).any():
        raise ValueError("Duplicate record and annotation sample pairs were found.")

    split_index_files = manifest.get("split_index_files", {})
    split_index_hashes = manifest.get("split_index_sha256", {})
    reviewed_split_index_hashes = {}
    for split_name in ("train", "validation", "test"):
        split_path = index_path.with_name(
            f"{index_path.stem}_{split_name}{index_path.suffix}"
        )
        if (
            not split_path.is_file()
            or split_index_files.get(split_name) != split_path.name
            or not split_index_hashes.get(split_name)
        ):
            raise ValueError(
                f"Manifest or split isolated index is missing for {split_name}. "
                "Rerun preprocessing before G1 review."
            )
        split_frame = pd.read_csv(split_path)
        expected_frame = frame.loc[frame["split"] == split_name].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(
                split_frame.reset_index(drop=True),
                expected_frame,
                check_dtype=False,
                check_like=False,
            )
        except AssertionError as exc:
            raise ValueError(
                f"Split isolated {split_name} index does not exactly match the full index."
            ) from exc
        digest = sha256_file(split_path)
        if digest != split_index_hashes[split_name]:
            raise ValueError(
                f"Split isolated {split_name} index hash differs from the manifest."
            )
        reviewed_split_index_hashes[split_name] = digest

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
    primary_support = support.reindex(columns=primary_classes, fill_value=0)
    excluded_support = support.reindex(
        columns=tuple(name for name in AAMI_CLASSES if name not in primary_classes),
        fill_value=0,
    )
    patient_support = {
        split_name: {
            class_name: int(
                frame.loc[
                    (frame["split"] == split_name) & (frame["label"] == class_name),
                    "subject_group",
                ].nunique()
            )
            for class_name in AAMI_CLASSES
        }
        for split_name in ("train", "validation", "test")
    }
    for split_name in ("train", "validation", "test"):
        for required_class in primary_classes:
            if int(support.loc[split_name, required_class]) <= 0:
                raise ValueError(
                    f"{split_name} split has no primary {required_class} beats."
                )
            if patient_support[split_name][required_class] <= 0:
                raise ValueError(
                    f"{split_name} split has no independent patient supporting "
                    f"primary class {required_class}."
                )
    record_metadata = manifest.get("record_metadata", {})
    raw_hashes = manifest.get("raw_file_sha256", {})
    expected_names = {f"{int(record):03d}" for record in expected.all_records}
    if set(record_metadata) != expected_names:
        raise ValueError("Manifest record metadata does not match the registered record set.")
    if set(raw_hashes) != expected_names:
        raise ValueError("Manifest raw file hashes do not match the registered record set.")
    signal_checks = {}
    for record in expected.all_records:
        record_name = f"{int(record):03d}"
        signal_path = signal_dir / f"{record_name}.npy"
        if not signal_path.is_file():
            raise FileNotFoundError(f"Missing continuous signal cache: {signal_path}")
        signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        metadata = record_metadata[record_name]
        file_hashes = raw_hashes[record_name]
        if set(file_hashes) != {"hea", "dat", "atr"}:
            raise ValueError(f"Manifest raw file hashes are incomplete for record {record}.")
        for extension, expected_hash in file_hashes.items():
            raw_path = raw_root / f"{record_name}.{extension}"
            if not raw_path.is_file() or sha256_file(raw_path) != expected_hash:
                raise ValueError(
                    f"Raw source file is missing or changed: {raw_path}. Reprocess the dataset."
                )
        if signal.ndim != 1 or len(signal) == 0:
            raise ValueError(f"Invalid signal cache shape for record {record}.")
        if not np.isfinite(signal).all():
            raise ValueError(f"Signal cache contains non-finite samples for record {record}.")
        if int(metadata.get("samples", -1)) != int(signal.shape[0]):
            raise ValueError(f"Manifest sample count does not match record {record}.")
        if str(metadata.get("lead_name", "")).strip().upper() != str(data_cfg["lead_name"]).strip().upper():
            raise ValueError(f"Manifest lead metadata does not match record {record}.")
        if str(metadata.get("split", "")) != expected_split[int(record)]:
            raise ValueError(f"Manifest split metadata does not match record {record}.")
        if str(metadata.get("subject_group", "")) != subject_group(int(record)):
            raise ValueError(f"Manifest patient group does not match record {record}.")
        record_rows = frame.loc[frame["record"].astype(int) == int(record), "sample"]
        if record_rows.empty or record_rows.astype(int).min() < 0 or record_rows.astype(int).max() >= len(signal):
            raise ValueError(f"Annotation sample indices are invalid for record {record}.")
        signal_checks[record_name] = int(signal.shape[0])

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
        "split_index_files": split_index_files,
        "split_index_sha256": reviewed_split_index_hashes,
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
        "beat_support_all_aami_annotations": support.to_dict(),
        "independent_patient_support_by_class": patient_support,
        "primary_classes": list(primary_classes),
        "primary_task_beat_support": primary_support.to_dict(),
        "excluded_class_support": excluded_support.to_dict(),
        "q_excluded_from_primary_training_validation_and_test": True,
        "total_aami_target_beats": int(len(frame)),
        "subject_groups": int(frame["subject_group"].nunique()),
        "signal_samples": signal_checks,
        "test_labels_inspected_for_data_integrity": True,
        "test_data_used_for_model_selection": False,
    }
    write_json_atomic(output_path, report)
    print(json.dumps({
        "status": report["status"],
        "record_counts": report["record_counts"],
        "all_aami_beat_support": report["beat_support_all_aami_annotations"],
        "primary_patient_support": {
            split_name: {
                class_name: report["independent_patient_support_by_class"][split_name][class_name]
                for class_name in primary_classes
            }
            for split_name in ("train", "validation", "test")
        },
        "approval_file": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    main()
