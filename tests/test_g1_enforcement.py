import json
from pathlib import Path

import pytest

from ecgstudy import experiment


def make_g1_fixture(tmp_path, monkeypatch):
    config_path = tmp_path / "base.yaml"
    config_path.write_text("test: config\n", encoding="utf-8")
    index_path = tmp_path / "mitbih_index_strict_subject.csv"
    index_path.write_text("record,sample,label\n100,10,N\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest_strict_subject.json"
    manifest_path.write_text('{"protocol":"strict_subject"}\n', encoding="utf-8")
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
        "manifest_sha256": experiment.sha256_file(manifest_path),
    }
    gate_path.write_text(json.dumps(approval), encoding="utf-8")
    config = {
        "protocol": "strict_subject",
        "data": {"mitbih": {"primary_classes": ["N", "S", "V", "F"]}},
        "paths": {"results": str(results)},
    }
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
