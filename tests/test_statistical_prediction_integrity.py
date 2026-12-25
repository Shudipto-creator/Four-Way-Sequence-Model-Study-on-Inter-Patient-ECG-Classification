from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecgstudy.utils import sha256_file


_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "statistical_analysis.py"
)
_SPEC = importlib.util.spec_from_file_location("statistical_analysis", _SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load statistical analysis from {_SCRIPT_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

load_prediction_for_run = _MODULE.load_prediction_for_run


def make_primary_prediction_artifact(results_root: Path):
    run_id = "mitbih_bilstm_3s_seed0_strict_subject_full"
    metadata_dir = results_root / "metadata"
    prediction_dir = results_root / "preds"
    metadata_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)

    prediction_path = prediction_dir / f"{run_id}.npz"
    y_true = np.asarray([0, 1, 2, 3], dtype=np.int64)
    np.savez_compressed(
        prediction_path,
        y_true=y_true,
        y_pred=y_true.copy(),
        subject_groups=np.asarray(["p100", "p101", "p103", "p105"]),
        records=np.asarray([100, 101, 103, 105], dtype=np.int64),
        samples=np.asarray([100, 200, 300, 400], dtype=np.int64),
    )
    metadata = {
        "run_id": run_id,
        "git_commit": "commit-a",
        "config_sha256": "config-a",
        "protocol": "strict_subject",
        "test_examples": 4,
        "predictions_sha256": sha256_file(prediction_path),
    }
    metadata_path = metadata_dir / f"{run_id}.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    row = pd.Series({
        "run_id": run_id,
        "git_commit": "commit-a",
        "config_sha256": "config-a",
        "protocol": "strict_subject",
    })
    return prediction_path, metadata_path, row


def test_statistical_loader_accepts_prediction_only_when_run_hash_matches(tmp_path):
    _prediction_path, _metadata_path, row = make_primary_prediction_artifact(tmp_path)
    bundle = load_prediction_for_run(tmp_path, row)

    np.testing.assert_array_equal(bundle["y_true"], np.asarray([0, 1, 2, 3]))
    np.testing.assert_array_equal(bundle["records"], np.asarray([100, 101, 103, 105]))
    assert bundle["subject_groups"].tolist() == ["p100", "p101", "p103", "p105"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("run_id", "different_run"),
        ("git_commit", "different_commit"),
        ("config_sha256", "different_config"),
        ("protocol", "canonical_record"),
    ],
)
def test_statistical_loader_rejects_metadata_identity_mismatch(
    tmp_path, field, value
):
    _prediction_path, metadata_path, row = make_primary_prediction_artifact(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RuntimeError, match=f"metadata {field} mismatch"):
        load_prediction_for_run(tmp_path, row)


def test_statistical_loader_rejects_prediction_archive_tampering(tmp_path):
    prediction_path, _metadata_path, row = make_primary_prediction_artifact(tmp_path)
    prediction_path.write_bytes(prediction_path.read_bytes() + b"tampered")

    with pytest.raises(RuntimeError, match="prediction archive hash mismatch"):
        load_prediction_for_run(tmp_path, row)


def test_statistical_loader_rejects_missing_prediction_hash(tmp_path):
    _prediction_path, metadata_path, row = make_primary_prediction_artifact(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("predictions_sha256")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RuntimeError, match="prediction archive hash mismatch"):
        load_prediction_for_run(tmp_path, row)


def test_statistical_loader_rejects_missing_metadata(tmp_path):
    run_id = "missing_metadata"
    row = pd.Series({
        "run_id": run_id,
        "git_commit": "commit-a",
        "config_sha256": "config-a",
        "protocol": "strict_subject",
    })
    with pytest.raises(FileNotFoundError, match="Missing run metadata"):
        load_prediction_for_run(tmp_path, row)



def test_statistical_loader_rejects_hash_valid_but_truncated_prediction_archive(tmp_path):
    prediction_path, metadata_path, row = make_primary_prediction_artifact(tmp_path)
    with np.load(prediction_path, allow_pickle=False) as archive:
        truncated = {key: np.asarray(archive[key])[:3] for key in archive.files}
    np.savez_compressed(prediction_path, **truncated)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["predictions_sha256"] = sha256_file(prediction_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RuntimeError, match="contains 3 beat rows, expected 4"):
        load_prediction_for_run(tmp_path, row)


def test_statistical_loader_rejects_non_integer_beat_identities(tmp_path):
    prediction_path, metadata_path, row = make_primary_prediction_artifact(tmp_path)
    with np.load(prediction_path, allow_pickle=False) as archive:
        values = {key: np.asarray(archive[key]) for key in archive.files}
    values["samples"] = np.asarray([100.0, 200.5, 300.0, 400.0])
    np.savez_compressed(prediction_path, **values)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["predictions_sha256"] = sha256_file(prediction_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="samples must use an integer data type"):
        load_prediction_for_run(tmp_path, row)


def test_statistical_loader_rejects_non_integer_prediction_labels(tmp_path):
    prediction_path, metadata_path, row = make_primary_prediction_artifact(tmp_path)
    with np.load(prediction_path, allow_pickle=False) as archive:
        values = {key: np.asarray(archive[key]) for key in archive.files}
    values["y_pred"] = values["y_pred"].astype(np.float32)
    np.savez_compressed(prediction_path, **values)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["predictions_sha256"] = sha256_file(prediction_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="y_pred must use an integer data type"):
        load_prediction_for_run(tmp_path, row)
