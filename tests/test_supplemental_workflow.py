import ast
import json
from pathlib import Path

import pytest
import yaml

from ecgstudy import supplemental


MODEL_NAMES = supplemental.SUPPLEMENTAL_MODEL_NAMES
WINDOWS = supplemental.SUPPLEMENTAL_WINDOWS


def make_g5_report(commit, config_hash):
    measurements = {
        name: {
            str(float(window)): {
                "status": "completed",
                "epoch_time_s": 1.0 + index,
                "peak_allocated_mb": 1200.0 + index,
            }
            for index, window in enumerate(WINDOWS)
        }
        for name in supplemental.SUPPLEMENTAL_WAVEFORM_MODELS
    }
    measurements["rr_only"] = {
        "3.0": {
            "status": "completed",
            "epoch_time_s": 0.4,
            "peak_allocated_mb": 200.0,
        }
    }
    return {
        "gate": "G5",
        "status": "measured_not_approved",
        "git_commit": commit,
        "config_sha256": config_hash,
        "test_records_touched": False,
        "models": {name: dict(measurements[name].get("3.0", measurements[name]["3.0"])) for name in MODEL_NAMES},
        "window_measurements": measurements,
        "windows_seconds": list(WINDOWS),
    }


def make_config(tmp_path):
    path = tmp_path / "base.yaml"
    config = {"training": {"max_epochs": 60}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config


def test_g5_accepts_complete_separate_supplemental_timing_matrix(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    result = supplemental.validate_supplemental_g5_report(
        report, path, config, require_approved=False
    )
    assert result["gate"] == "G5"


def test_g5_rejects_incomplete_waveform_context_grid(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    del report["window_measurements"]["multiscale_cnn"]["12.0"]
    with pytest.raises(RuntimeError, match="complete four context timing grid"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )


def test_g5_rejects_rr_only_timing_at_multiple_contexts(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    report["window_measurements"]["rr_only"]["12.0"] = dict(
        report["window_measurements"]["rr_only"]["3.0"]
    )
    with pytest.raises(RuntimeError, match="measured once at the three second reference"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )


def test_g5_rejects_cpu_or_missing_memory_measurements(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    report["window_measurements"]["rr_only"]["3.0"]["peak_allocated_mb"] = None
    with pytest.raises(ValueError, match="peak memory"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )


def test_g5_approved_tier_requires_its_exact_registered_contexts(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    report["status"] = "approved_after_supplemental_budget_review"
    report["approved_by_source_revision"] = "commit-a"
    report["approved_tier"] = "B"
    report["tier_estimate"] = {
        "selected_windows_seconds": [0.8, 3.0, 12.0]
    }
    accepted = supplemental.validate_supplemental_g5_report(
        report, path, config, require_approved=True
    )
    assert accepted["approved_tier"] == "B"

    report["tier_estimate"]["selected_windows_seconds"] = [0.8, 6.0]
    with pytest.raises(RuntimeError, match="does not match its approved tier"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=True
        )


def test_g5_rejects_stale_source_or_configuration(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-current")
    report = make_g5_report("commit-old", supplemental.sha256_file(path))
    with pytest.raises(RuntimeError, match="different source revision"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )

    report = make_g5_report("commit-current", "wrong-config")
    with pytest.raises(RuntimeError, match="different configuration"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )


def test_supplemental_learning_rate_file_requires_all_models_and_exact_provenance(
    tmp_path, monkeypatch
):
    path, _config = make_config(tmp_path)
    output = tmp_path / "supplemental_learning_rates.json"
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    payload = {
        "git_commit": "commit-a",
        "config_sha256": supplemental.sha256_file(path),
        "rr_feature_metadata_sha256": "rr-sha",
        "models": {
            name: {"learning_rate": 0.0005}
            for name in MODEL_NAMES
        },
    }
    output.write_text(json.dumps(payload), encoding="utf-8")
    accepted, digest = supplemental.load_supplemental_learning_rates(
        output, path, {"metadata_sha256": "rr-sha"}
    )
    assert set(accepted["models"]) == set(MODEL_NAMES)
    assert digest == supplemental.sha256_file(output)

    payload["models"].pop("rr_only")
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="cover all three registered controls"):
        supplemental.load_supplemental_learning_rates(
            output, path, {"metadata_sha256": "rr-sha"}
        )


def test_supplemental_learning_rate_file_rejects_changed_rr_artifacts(
    tmp_path, monkeypatch
):
    path, _config = make_config(tmp_path)
    output = tmp_path / "supplemental_learning_rates.json"
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    payload = {
        "git_commit": "commit-a",
        "config_sha256": supplemental.sha256_file(path),
        "rr_feature_metadata_sha256": "old-rr-sha",
        "models": {name: {"learning_rate": 0.0005} for name in MODEL_NAMES},
    }
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different RR feature artifacts"):
        supplemental.load_supplemental_learning_rates(
            output, path, {"metadata_sha256": "new-rr-sha"}
        )


def test_supplemental_runner_constructs_test_split_only_after_checkpoint_fit():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental.py"
    )
    module = ast.parse(script_path.read_text(encoding="utf-8"))
    main = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    fit_line = next(
        node.lineno for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fit"
    )
    test_dataset_lines = []
    for node in ast.walk(main):
        if not isinstance(node, ast.Call):
            continue
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "build_supplemental_datasets"
        ):
            continue
        for keyword in node.keywords:
            if keyword.arg == "split_names" and isinstance(keyword.value, ast.Tuple):
                values = [
                    item.value for item in keyword.value.elts
                    if isinstance(item, ast.Constant)
                ]
                if values == ["test"]:
                    test_dataset_lines.append(node.lineno)
    assert len(test_dataset_lines) == 1
    assert test_dataset_lines[0] > fit_line


def test_supplemental_ledger_is_separate_from_primary_run_ledger():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental.py"
    )
    source = script_path.read_text(encoding="utf-8")
    assert 'results_root / "supplemental" / "runs.csv"' in source
    assert "RUN_COLUMNS" not in source


from pathlib import Path
from ecgstudy import supplemental


def test_tier_c_includes_three_second_waveform_reference():
    assert supplemental.SUPPLEMENTAL_TIER_WINDOWS["C"] == (0.8, 3.0, 6.0)


def test_supplemental_matrix_runs_three_second_reference_in_tier_c():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental_matrix.sh"
    source = script.read_text(encoding="utf-8")
    assert "WINDOWS=(0.8 3 6)" in source
    assert 'python scripts/run_supplemental.py --config "$CONFIG" --model rr_only --window 3 --seed "$SEED"' in source
