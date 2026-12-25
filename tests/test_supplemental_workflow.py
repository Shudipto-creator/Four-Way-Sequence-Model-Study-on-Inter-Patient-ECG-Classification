import ast
import json
from pathlib import Path

import pytest
import yaml

from ecgstudy import supplemental

import importlib.util

_APPROVAL_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "approve_supplemental_compute.py"
)
_APPROVAL_SPEC = importlib.util.spec_from_file_location(
    "approve_supplemental_compute", _APPROVAL_SCRIPT
)
if _APPROVAL_SPEC is None or _APPROVAL_SPEC.loader is None:
    raise ImportError(f"Cannot load supplemental compute approval from {_APPROVAL_SCRIPT}")
_APPROVAL_MODULE = importlib.util.module_from_spec(_APPROVAL_SPEC)
_APPROVAL_SPEC.loader.exec_module(_APPROVAL_MODULE)
calculate_supplemental_upper_bounds = _APPROVAL_MODULE.calculate_supplemental_upper_bounds


MODEL_NAMES = supplemental.SUPPLEMENTAL_MODEL_NAMES
WINDOWS = supplemental.SUPPLEMENTAL_WINDOWS


def make_g5_report(commit, config_hash):
    contexts = {
        name: list(keys)
        for name, keys in supplemental.SUPPLEMENTAL_CONTEXT_KEYS.items()
    }
    measurements = {
        name: {
            key: {
                "status": "completed",
                "epoch_time_s": 1.0 + index,
                "peak_allocated_mb": 1200.0 + index,
            }
            for index, key in enumerate(contexts[name])
        }
        for name in MODEL_NAMES
    }
    return {
        "gate": "G5",
        "status": "measured_not_approved",
        "git_commit": commit,
        "config_sha256": config_hash,
        "test_records_touched": False,
        "models": {
            name: dict(
                measurements[name][
                    supplemental.SUPPLEMENTAL_LR_SELECTION_KEYS[name]
                ]
            )
            for name in MODEL_NAMES
        },
        "window_measurements": measurements,
        "contexts_by_model": contexts,
        "learning_rate_selection_key_by_model": dict(
            supplemental.SUPPLEMENTAL_LR_SELECTION_KEYS
        ),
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
    del report["window_measurements"]["multiscale_cnn"]["12"]
    with pytest.raises(RuntimeError, match="complete four context timing grid"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )


def test_g5_rejects_rr_only_timing_at_multiple_contexts(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    report["window_measurements"]["rr_only"]["12"] = dict(
        report["window_measurements"]["rr_only"]["context_independent"]
    )
    with pytest.raises(RuntimeError, match="context independent and must be measured once"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )


def test_g5_rejects_cpu_or_missing_memory_measurements(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    report["window_measurements"]["rr_only"]["context_independent"]["peak_allocated_mb"] = None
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
            isinstance(node.func, ast.Name)
            and node.func.id == "build_supplemental_dataset"
        ):
            continue
        if (
            len(node.args) >= 3
            and isinstance(node.args[2], ast.Constant)
            and node.args[2].value == "test"
        ):
            test_dataset_lines.append(node.lineno)
    assert len(test_dataset_lines) == 1
    assert test_dataset_lines[0] > fit_line



def test_supplemental_ledger_is_separate_from_primary_run_ledger():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental.py"
    )
    source = script_path.read_text(encoding="utf-8")
    assert 'ledger_path = root / "runs.csv"' in source
    assert 'supplemental_root(base)' in source
    assert "RUN_COLUMNS" not in source



def test_supplemental_matrix_runs_the_a16_unique_condition_design():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental_matrix.sh"
    source = script.read_text(encoding="utf-8")
    assert "WINDOWS=(0.8 3 6 12)" in source
    assert "SEEDS=(0 1 2 3 4)" in source
    assert "MODEL in multiscale_cnn multiscale_cnn_rr" in source
    assert "--model rr_only" in source
    assert "--supplemental-config" in source
    assert "analyze_supplemental.py" in source



def test_complete_g5_measurement_report_is_accepted_by_g4_budget_calculator(
    tmp_path, monkeypatch
):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))

    supplemental.validate_supplemental_g5_report(
        report, path, config, require_approved=False
    )
    estimate = calculate_supplemental_upper_bounds(
        report, max_epochs=60, seed_count=5, lr_count=3
    )

    assert estimate["unique_fitted_condition_count"] == 9
    assert set(estimate["per_model_window_seconds"]) == {
        "multiscale_cnn:0.8",
        "multiscale_cnn:3",
        "multiscale_cnn:6",
        "multiscale_cnn:12",
        "multiscale_cnn_rr:0.8",
        "multiscale_cnn_rr:3",
        "multiscale_cnn_rr:6",
        "multiscale_cnn_rr:12",
        "rr_only:context_independent",
    }


def test_g5_rejects_context_map_that_would_break_g4_approval(tmp_path, monkeypatch):
    path, config = make_config(tmp_path)
    monkeypatch.setattr(supplemental, "get_git_commit", lambda: "commit-a")
    report = make_g5_report("commit-a", supplemental.sha256_file(path))
    report["contexts_by_model"]["rr_only"] = ["3"]

    with pytest.raises(RuntimeError, match="context metadata differs"):
        supplemental.validate_supplemental_g5_report(
            report, path, config, require_approved=False
        )



def _write_supplemental_context_configs(tmp_path, seeds=(0, 1, 2, 3, 4)):
    base_path = tmp_path / "base.yaml"
    supplemental_path = tmp_path / "supplemental.yaml"
    base = {
        "protocol": "strict_subject",
        "data": {"mitbih": {"primary_classes": ["N", "S", "V", "F"]}},
        "paths": {
            "results": str(tmp_path / "results"),
            "processed_data": str(tmp_path / "processed"),
        },
    }
    supplemental = {
        "protocol": "strict_subject",
        "models": list(MODEL_NAMES),
        "windows_seconds": list(WINDOWS),
        "context_independent_models": ["rr_only"],
        "context_independent_reference_window_seconds": 3.0,
        "seeds": list(seeds),
        "learning_rate_grid": [0.001, 0.0005, 0.0002],
        "learning_rate_selection_window_seconds": 3.0,
        "learning_rate_selection_seed": 0,
    }
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    supplemental_path.write_text(yaml.safe_dump(supplemental), encoding="utf-8")
    return base_path, supplemental_path


def test_supplemental_context_accepts_only_the_exact_matrix_seed_ids(tmp_path):
    base_path, supplemental_path = _write_supplemental_context_configs(tmp_path)
    context = supplemental.load_supplemental_context(
        base_path, supplemental_path, require_g1=False, require_rr=False
    )
    assert context["seeds"] == (0, 1, 2, 3, 4)


@pytest.mark.parametrize("seeds", [
    (1, 2, 3, 4, 5),
    (0, 1, 2, 3),
    (0, 1, 2, 3, 4, 5),
    (0, 1, 1, 3, 4),
])
def test_supplemental_context_rejects_seed_ids_not_supported_by_matrix_runner(
    tmp_path, seeds
):
    base_path, supplemental_path = _write_supplemental_context_configs(
        tmp_path, seeds=seeds
    )
    with pytest.raises(ValueError, match="exactly match the registered matrix"):
        supplemental.load_supplemental_context(
            base_path, supplemental_path, require_g1=False, require_rr=False
        )
