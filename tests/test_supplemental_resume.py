from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from ecgstudy.supplemental import SUPPLEMENTAL_LEDGER_COLUMNS
from ecgstudy.utils import append_csv_row, sha256_file


_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_supplemental.py"
_SPEC = importlib.util.spec_from_file_location("run_supplemental", _SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load supplemental runner from {_SCRIPT_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

_verify_completed_run = _MODULE._verify_completed_run


def make_completed_run(tmp_path: Path):
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    artifacts = {
        "checkpoint.pt": b"checkpoint bytes",
        "history.csv": b"epoch,loss\n1,0.1\n",
        "predictions.npz": b"prediction bytes",
    }
    for filename, payload in artifacts.items():
        (run_directory / filename).write_bytes(payload)

    ledger_row = {column: "" for column in SUPPLEMENTAL_LEDGER_COLUMNS}
    ledger_row.update({
        "run_id": "supplemental_multiscale_cnn_3s_seed0_strict_subject",
        "timestamp": "2026-12-25T12:00:00Z",
        "git_commit": "commit-a",
        "config_sha256": "base-config-sha",
        "rr_feature_metadata_sha256": "rr-metadata-sha",
        "protocol": "strict_subject",
        "dataset": "MIT-BIH",
        "task": "supplemental N, S, V, F beat classification",
        "model": "multiscale_cnn",
        "window_s": 3.0,
        "seed": 0,
        "learning_rate": 0.0005,
        "params": 120000,
        "epochs_run": 20,
        "best_epoch": 16,
        "val_macro_f1": 0.81,
        "test_macro_f1_4": 0.79,
        "f1_N": 0.91,
        "f1_S": 0.63,
        "f1_V": 0.84,
        "f1_F": 0.78,
        "support_N": 100,
        "support_S": 20,
        "support_V": 30,
        "support_F": 10,
        "train_time_s": 30.0,
        "epoch_time_s": 1.5,
        "train_throughput_sps": 900.0,
        "gpu": "Test GPU",
        "precision_mode": "fp32",
        "test_examples": 160,
        "run_directory": str(run_directory),
    })
    expected = {
        "run_id": ledger_row["run_id"],
        "git_commit": ledger_row["git_commit"],
        "base_config_sha256": ledger_row["config_sha256"],
        "supplemental_config_sha256": "supp-config-sha",
        "rr_feature_metadata_sha256": ledger_row["rr_feature_metadata_sha256"],
        "g1_approval_sha256": "g1-sha",
        "g2_capacity_sha256": "g2-sha",
        "g3_overfit_sha256": "g3-sha",
        "g4_approval_sha256": "g4-sha",
        "g5_learning_rates_sha256": "g5-sha",
        "model": ledger_row["model"],
        "context_key": "3",
        "window_seconds": 3.0,
        "seed": 0,
        "learning_rate": 0.0005,
    }
    metadata = {
        **expected,
        "status": "complete",
        "ledger_row": ledger_row,
        "checkpoint_sha256": sha256_file(run_directory / "checkpoint.pt"),
        "history_sha256": sha256_file(run_directory / "history.csv"),
        "predictions_sha256": sha256_file(run_directory / "predictions.npz"),
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, sort_keys=True),
        encoding="utf-8",
    )
    return run_directory, expected, ledger_row


def test_resume_appends_missing_ledger_row_once(tmp_path):
    run_directory, expected, ledger_row = make_completed_run(tmp_path)
    ledger_path = tmp_path / "runs.csv"

    result = _verify_completed_run(run_directory, expected, ledger_path)

    assert result == {"run_id": expected["run_id"], "status": "already_complete"}
    with ledger_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [{key: "" if value is None else str(value) for key, value in ledger_row.items()}]

    second = _verify_completed_run(run_directory, expected, ledger_path)
    assert second == result
    with ledger_path.open("r", encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 1


def test_resume_rejects_ledger_row_that_disagrees_with_metadata(tmp_path):
    run_directory, expected, ledger_row = make_completed_run(tmp_path)
    ledger_path = tmp_path / "runs.csv"
    conflicting = dict(ledger_row)
    conflicting["test_macro_f1_4"] = 0.12
    append_csv_row(ledger_path, conflicting, SUPPLEMENTAL_LEDGER_COLUMNS)

    with pytest.raises(RuntimeError, match="disagrees with completed run metadata"):
        _verify_completed_run(run_directory, expected, ledger_path)


def test_resume_rejects_duplicate_ledger_run_ids(tmp_path):
    run_directory, expected, ledger_row = make_completed_run(tmp_path)
    ledger_path = tmp_path / "runs.csv"
    append_csv_row(ledger_path, ledger_row, SUPPLEMENTAL_LEDGER_COLUMNS)
    append_csv_row(ledger_path, ledger_row, SUPPLEMENTAL_LEDGER_COLUMNS)

    with pytest.raises(RuntimeError, match="contains 2 rows for run"):
        _verify_completed_run(run_directory, expected, ledger_path)


def test_resume_rejects_changed_checkpoint_even_when_ledger_is_valid(tmp_path):
    run_directory, expected, _ledger_row = make_completed_run(tmp_path)
    ledger_path = tmp_path / "runs.csv"
    (run_directory / "checkpoint.pt").write_bytes(b"changed checkpoint")

    with pytest.raises(RuntimeError, match="checkpoint.pt is missing or corrupt"):
        _verify_completed_run(run_directory, expected, ledger_path)
