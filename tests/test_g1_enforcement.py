import json
from pathlib import Path

import pytest
import yaml

from ecgstudy import experiment


def make_g1_fixture(tmp_path, monkeypatch):
    config_path = tmp_path / "base.yaml"
    config = {
        "protocol": "strict_subject",
        "data": {"mitbih": {
            "primary_classes": ["N", "S", "V", "F"],
            "excluded_from_primary_task": ["Q"],
            "database": "mitdb",
            "sampling_rate": 360,
            "lead_name": "MLII",
            "exclude_records": [102, 104, 107, 217],
            "ds1_records": [101, 201],
            "ds2_records": [100, 202],
            "shared_subject_record_pairs": [[201, 202]],
            "strict_subject_test_exclude_from_ds2": [202],
            "strict_subject_train_add_from_ds2": [202],
            "validation_records_file": "configs/val_records.txt",
            "window_seconds": [0.8, 3.0, 6.0, 12.0],
            "bandpass_hz": [0.5, 40.0],
            "filter_order": 4,
            "normalization": "per_record_zscore",
        }},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    index_path = tmp_path / "mitbih_index_strict_subject.csv"
    index_path.write_text(
        "record,sample,label,split,subject_group\n100,10,N,train,subject_100\n",
        encoding="utf-8",
    )
    split_index_files = {}
    split_index_sha256 = {}
    for split_name, record, label in (
        ("train", 100, "N"),
        ("validation", 101, "S"),
        ("test", 102, "V"),
    ):
        split_path = index_path.with_name(
            f"{index_path.stem}_{split_name}{index_path.suffix}"
        )
        split_path.write_text(
            "record,sample,label,split,subject_group\n"
            f"{record},10,{label},{split_name},subject_{record}\n",
            encoding="utf-8",
        )
        split_index_files[split_name] = split_path.name
        split_index_sha256[split_name] = experiment.sha256_file(split_path)
    manifest_path = tmp_path / "manifest_strict_subject.json"
    manifest_path.write_text(json.dumps({
        "protocol": "strict_subject",
        "split_index_files": split_index_files,
        "split_index_sha256": split_index_sha256,
    }), encoding="utf-8")
    results = tmp_path / "results"
    gate_path = results / "gates" / "G1_data_approval.json"
    gate_path.parent.mkdir(parents=True)
    monkeypatch.setattr(experiment, "get_git_commit", lambda: "commit-a")
    approval = {
        "status": "approved_after_data_review",
        "git_commit": "commit-a",
        "config_sha256": experiment.sha256_file(config_path),
        "protocol": "strict_subject",
        "primary_classes": ["N", "S", "V", "F"],
        "index_sha256": experiment.sha256_file(index_path),
        "split_index_files": split_index_files,
        "split_index_sha256": split_index_sha256,
        "manifest_sha256": experiment.sha256_file(manifest_path),
    }
    gate_path.write_text(json.dumps(approval), encoding="utf-8")
    config["paths"] = {"results": str(results)}
    return config_path, config, index_path, approval


def test_g1_validator_accepts_only_current_reviewed_data_and_config(tmp_path, monkeypatch):
    config_path, config, index_path, approval = make_g1_fixture(tmp_path, monkeypatch)
    result = experiment.validate_g1_data_approval(config_path, config, index_path)
    assert result == approval


def test_g1_validator_rejects_old_source_revision(tmp_path, monkeypatch):
    config_path, config, index_path, approval = make_g1_fixture(tmp_path, monkeypatch)
    approval["git_commit"] = "older-commit"
    gate_path = Path(config["paths"]["results"]) / "gates" / "G1_data_approval.json"
    gate_path.write_text(json.dumps(approval), encoding="utf-8")
    with pytest.raises(RuntimeError, match="source revision"):
        experiment.validate_g1_data_approval(config_path, config, index_path)



def test_g1_validator_rejects_data_protocol_override(tmp_path, monkeypatch):
    config_path, config, index_path, approval = make_g1_fixture(tmp_path, monkeypatch)
    changed = dict(config)
    changed["data"] = {"mitbih": dict(config["data"]["mitbih"])}
    changed["data"]["mitbih"]["lead_name"] = "V1"
    with pytest.raises(RuntimeError, match="lead_name"):
        experiment.validate_g1_data_approval(config_path, changed, index_path)


def test_g1_validator_rejects_missing_q_exclusion_policy(tmp_path, monkeypatch):
    config_path, config, index_path, approval = make_g1_fixture(tmp_path, monkeypatch)
    changed = dict(config)
    changed["data"] = {"mitbih": dict(config["data"]["mitbih"])}
    changed["data"]["mitbih"]["excluded_from_primary_task"] = []
    with pytest.raises(RuntimeError, match="excluded_from_primary_task"):
        experiment.validate_g1_data_approval(config_path, changed, index_path)



def test_g1_validator_rejects_missing_split_isolated_index(tmp_path, monkeypatch):
    config_path, config, index_path, approval = make_g1_fixture(tmp_path, monkeypatch)
    validation_path = index_path.with_name(
        f"{index_path.stem}_validation{index_path.suffix}"
    )
    validation_path.unlink()
    with pytest.raises(RuntimeError, match="validation"):
        experiment.validate_g1_data_approval(config_path, config, index_path)


def test_g1_validator_rejects_modified_split_isolated_index(tmp_path, monkeypatch):
    config_path, config, index_path, approval = make_g1_fixture(tmp_path, monkeypatch)
    train_path = index_path.with_name(f"{index_path.stem}_train{index_path.suffix}")
    train_path.write_text(
        train_path.read_text(encoding="utf-8")
        + "101,11,N,train,subject_101\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="train"):
        experiment.validate_g1_data_approval(config_path, config, index_path)
