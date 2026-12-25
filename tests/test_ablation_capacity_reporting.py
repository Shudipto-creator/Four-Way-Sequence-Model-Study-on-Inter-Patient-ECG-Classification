import json

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_ablations.py"
SPEC = importlib.util.spec_from_file_location("analyze_ablations", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load ablation analysis from {SCRIPT_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

validate_capacity_metadata = MODULE.validate_capacity_metadata


EXPECTED = {
    "mamba": True,
    "local": True,
    "summary": False,
    "attention_projection": True,
    "gate_projection": True,
}


def make_metadata(root, run_id, **overrides):
    metadata_dir = root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    capacity = {
        "model_name": "Hybrid-local_only",
        "variant": "local_only",
        "experiment_tag": None,
        "trainable_parameters": 1200,
        "registered_parameters": 1200,
        "active_components": dict(EXPECTED),
    }
    capacity.update(overrides)
    path = metadata_dir / f"{run_id}.json"
    path.write_text(
        json.dumps({"selected_model_capacity": capacity}),
        encoding="utf-8",
    )
    return path


def row(run_id="mitbih_hybrid_3s_seed0_strict_subject_local_only", **overrides):
    values = {
        "run_id": run_id,
        "model": "Hybrid-local_only",
        "variant": "local_only",
        "params": 1200,
    }
    values.update(overrides)
    return pd.Series(values)


def test_ablation_capacity_metadata_matches_ledger_and_active_modules(tmp_path):
    make_metadata(tmp_path, row()["run_id"])
    assert validate_capacity_metadata(tmp_path, row()) == 1200


def test_ablation_capacity_metadata_rejects_missing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match="selected-model capacity metadata"):
        validate_capacity_metadata(tmp_path, row())


def test_ablation_capacity_metadata_rejects_parameter_count_mismatch(tmp_path):
    make_metadata(tmp_path, row()["run_id"], trainable_parameters=1199)
    with pytest.raises(ValueError, match="parameter counts disagree"):
        validate_capacity_metadata(tmp_path, row())


def test_ablation_capacity_metadata_rejects_wrong_active_component_inventory(tmp_path):
    wrong = dict(EXPECTED)
    wrong["summary"] = True
    make_metadata(tmp_path, row()["run_id"], active_components=wrong)
    with pytest.raises(ValueError, match="active component inventory"):
        validate_capacity_metadata(tmp_path, row())


def test_ablation_capacity_metadata_rejects_sensitivity_tag_as_component_ablation(tmp_path):
    make_metadata(tmp_path, row()["run_id"], experiment_tag="radius32")
    with pytest.raises(ValueError, match="tagged sensitivity run"):
        validate_capacity_metadata(tmp_path, row())


def test_ablation_capacity_metadata_rejects_variant_mismatch(tmp_path):
    make_metadata(tmp_path, row()["run_id"])
    with pytest.raises(ValueError, match="architectural variant metadata"):
        validate_capacity_metadata(tmp_path, row(variant="summary_only"))


def test_ablation_capacity_metadata_rejects_model_name_mismatch(tmp_path):
    make_metadata(tmp_path, row()["run_id"])
    with pytest.raises(ValueError, match="model metadata"):
        validate_capacity_metadata(tmp_path, row(model="Hybrid-summary_only"))
