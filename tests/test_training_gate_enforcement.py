import json
from pathlib import Path

import pytest
import yaml

from ecgstudy import experiment


MODELS = ("bilstm", "transformer", "mamba", "hybrid")


def make_gate_fixture(tmp_path, monkeypatch, tier="A"):
    config_path = tmp_path / "base.yaml"
    config = {
        "protocol": "strict_subject",
        "model": {"parameter_match_tolerance": 0.10},
        "training": {"learning_rate_selection_window_seconds": 3.0},
        "paths": {"results": str(tmp_path / "results")},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    results = Path(config["paths"]["results"])
    (results / "metadata").mkdir(parents=True)
    (results / "gates").mkdir(parents=True)
    commit = "commit-a"
    monkeypatch.setattr(experiment, "get_git_commit", lambda: commit)
    config_hash = experiment.sha256_file(config_path)

    g2 = {
        "status": "PASS", "git_commit": commit, "config_sha256": config_hash,
        "counts": {name: 100 for name in MODELS},
        "relative_spread": 0.0, "within_target_tolerance": True,
    }
    g3 = {
        "status": "PASS", "git_commit": commit, "config_sha256": config_hash,
        "sample_count": 64, "primary_classes": ["N", "S", "V", "F"],
        "models": {name: {"status": "PASS"} for name in MODELS},
    }
    selected = experiment.G4_TIER_WINDOWS[tier]
    measurement = {
        "status": "completed", "epoch_time_s": 1.0, "peak_allocated_mb": 500.0,
    }
    g4 = {
        "status": "approved_after_measured_budget_review",
        "approved_tier": tier, "git_commit": commit, "config_sha256": config_hash,
        "test_records_touched": False,
        "models": {name: dict(measurement) for name in MODELS},
        "window_measurements": {
            name: {str(float(window)): dict(measurement) for window in selected}
            for name in MODELS
        },
        "tier_estimate": {"selected_windows_seconds": list(selected)},
    }
    (results / "metadata" / "parameter_match.json").write_text(json.dumps(g2), encoding="utf-8")
    (results / "gates" / "G3_single_batch_overfit.json").write_text(json.dumps(g3), encoding="utf-8")
    (results / "gates" / "G4_compute_budget.json").write_text(json.dumps(g4), encoding="utf-8")
    return config_path, config, results


def test_training_gate_approvals_accept_only_current_complete_evidence(tmp_path, monkeypatch):
    config_path, config, _ = make_gate_fixture(tmp_path, monkeypatch)
    reports = experiment.validate_training_gate_approvals(config_path, config, 0.8)
    assert set(reports) == {"G2", "G3", "G4"}


@pytest.mark.parametrize("gate_name", ["G2", "G3", "G4"])
def test_training_gate_approvals_reject_stale_revision(tmp_path, monkeypatch, gate_name):
    config_path, config, results = make_gate_fixture(tmp_path, monkeypatch)
    path = {
        "G2": results / "metadata" / "parameter_match.json",
        "G3": results / "gates" / "G3_single_batch_overfit.json",
        "G4": results / "gates" / "G4_compute_budget.json",
    }[gate_name]
    report = json.loads(path.read_text())
    report["git_commit"] = "stale-commit"
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match=gate_name):
        experiment.validate_training_gate_approvals(config_path, config, 0.8)


def test_training_gate_approvals_reject_unmeasured_window(tmp_path, monkeypatch):
    config_path, config, _ = make_gate_fixture(tmp_path, monkeypatch, tier="C")
    with pytest.raises(RuntimeError, match="not part of approved G4 tier"):
        experiment.validate_training_gate_approvals(config_path, config, 3.0)


def test_learning_rate_gate_can_use_measured_three_second_reference_in_tier_c(tmp_path, monkeypatch):
    config_path, config, _ = make_gate_fixture(tmp_path, monkeypatch, tier="C")
    reports = experiment.validate_training_gate_approvals(
        config_path, config, 3.0, purpose="learning_rate_selection"
    )
    assert set(reports) == {"G2", "G3", "G4"}


def test_g4_rejects_test_set_access_during_compute_gate(tmp_path, monkeypatch):
    config_path, config, results = make_gate_fixture(tmp_path, monkeypatch)
    path = results / "gates" / "G4_compute_budget.json"
    report = json.loads(path.read_text())
    report["test_records_touched"] = True
    path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="must not inspect test records"):
        experiment.validate_training_gate_approvals(config_path, config, 0.8)


def test_mitbih_test_loader_is_created_only_after_checkpoint_selection():
    import ast
    from pathlib import Path

    source_path = Path(__file__).resolve().parents[1] / "src" / "ecgstudy" / "experiment.py"
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    runner = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_mitbih_condition"
    )
    test_dataset_stores = [
        node.lineno for node in ast.walk(runner)
        if isinstance(node, ast.Name)
        and node.id == "test_ds"
        and isinstance(node.ctx, ast.Store)
    ]
    test_dataset_loads = [
        node.lineno for node in ast.walk(runner)
        if isinstance(node, ast.Name)
        and node.id == "test_ds"
        and isinstance(node.ctx, ast.Load)
    ]
    assert len(test_dataset_stores) == 1
    assert test_dataset_loads
    assert min(test_dataset_stores) < min(test_dataset_loads)

    test_loader_assignments = [
        node for node in ast.walk(runner)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "test_loader"
            for target in node.targets
        )
    ]
    assert len(test_loader_assignments) == 1
    assert test_loader_assignments[0].lineno > min(test_dataset_stores)
