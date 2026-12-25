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


def make_config(tmp_path):
    path = tmp_path / "base.yaml"
    config = {"training": {"max_epochs": 60}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, config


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






def test_supplemental_runner_defines_one_ledger_append_helper():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental.py"
    )
    module = ast.parse(script_path.read_text(encoding="utf-8"))
    helper_count = sum(
        isinstance(node, ast.FunctionDef) and node.name == "_ensure_ledger_row"
        for node in module.body
    )
    assert helper_count == 1


def test_supplemental_matrix_validates_primary_tier_a_before_training():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental_matrix.sh"
    source = script.read_text(encoding="utf-8")
    validate = source.index("--validate-primary-only")
    first_fit = source.index("scripts/run_supplemental.py")
    assert validate < first_fit


def test_top_level_runner_skips_supplemental_matrix_for_reduced_tiers():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_all.sh"
    source = script.read_text(encoding="utf-8")
    call = 'bash scripts/run_supplemental_matrix.sh "$CONFIG" "configs/supplemental.yaml"'
    assert source.count(call) == 1
    start = source.index('if [[ "$TIER" == "A" ]]; then', source.index("run_registered_ablation_matrix.py"))
    call_index = source.index(call)
    else_index = source.index("else", call_index)
    end_index = source.index("fi", else_index)
    assert start < call_index < else_index < end_index
