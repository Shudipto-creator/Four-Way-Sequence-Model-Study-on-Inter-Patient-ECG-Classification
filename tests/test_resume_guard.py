import json

import numpy as np
import pandas as pd
import pytest

from ecgstudy.resume import config_fingerprint, validate_completed_run
from ecgstudy.utils import sha256_file


def make_completed_run(root, run_id="mitbih_bilstm_3s_seed0_strict_subject_full",
                       commit="abc123", config_hash="cfg123"):
    for folder in ("metadata", "history", "preds", "checkpoints"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    checkpoint = root / "checkpoints" / f"{run_id}.pt"
    checkpoint.write_bytes(b"checkpoint")
    history = root / "history" / f"{run_id}.csv"
    pd.DataFrame({"epoch": [1, 2], "val_macro_f1": [0.2, 0.3]}).to_csv(history, index=False)

    y = np.asarray([0, 1, 2, 3], dtype=np.int64)
    probabilities = np.eye(4, dtype=np.float32)
    np.savez_compressed(
        root / "preds" / f"{run_id}.npz",
        y_true=y,
        y_pred=y,
        probabilities=probabilities,
        records=np.asarray([100, 100, 103, 103], dtype=np.int64),
        samples=np.asarray([10, 20, 30, 40], dtype=np.int64),
        subject_groups=np.asarray(["p100", "p100", "p103", "p103"]),
    )
    predictions = root / "preds" / f"{run_id}.npz"
    metadata = {
        "run_id": run_id,
        "git_commit": commit,
        "config_sha256": config_hash,
        "protocol": "strict_subject",
        "test_records": [100, 103],
        "test_examples": 4,
        "checkpoint": str(checkpoint),
        "history": str(history),
        "checkpoint_sha256": sha256_file(checkpoint),
        "history_sha256": sha256_file(history),
        "predictions_sha256": sha256_file(predictions),
    }
    (root / "metadata" / f"{run_id}.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    pd.DataFrame([{
        "run_id": run_id,
        "git_commit": commit,
        "config_sha256": config_hash,
        "protocol": "strict_subject",
    }]).to_csv(root / "runs.csv", index=False)
    return run_id


def test_missing_run_is_safe_to_start(tmp_path):
    assert not validate_completed_run(tmp_path, "new_run", "abc123", "cfg123")


def test_exact_completed_run_is_safe_to_skip(tmp_path):
    run_id = make_completed_run(tmp_path)
    assert validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


@pytest.mark.parametrize(
    ("commit", "config_hash", "message"),
    [
        ("old_commit", "cfg123", "source commit"),
        ("abc123", "old_config", "configuration hash"),
    ],
)
def test_stale_run_is_never_silently_skipped(tmp_path, commit, config_hash, message):
    run_id = make_completed_run(tmp_path, commit=commit, config_hash=config_hash)
    with pytest.raises(RuntimeError, match=message):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_duplicate_ledger_rows_are_rejected(tmp_path):
    run_id = make_completed_run(tmp_path)
    ledger = pd.read_csv(tmp_path / "runs.csv")
    pd.concat([ledger, ledger], ignore_index=True).to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(RuntimeError, match="found 2"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_missing_prediction_archive_is_rejected(tmp_path):
    run_id = make_completed_run(tmp_path)
    (tmp_path / "preds" / f"{run_id}.npz").unlink()
    with pytest.raises(RuntimeError, match="prediction archive"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_corrupt_prediction_identity_is_rejected(tmp_path):
    run_id = make_completed_run(tmp_path)
    archive = tmp_path / "preds" / f"{run_id}.npz"
    with np.load(archive, allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    values["samples"] = np.asarray([10, 10, 30, 40], dtype=np.int64)
    np.savez_compressed(archive, **values)
    metadata_path = tmp_path / "metadata" / f"{run_id}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["predictions_sha256"] = sha256_file(archive)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="duplicate beat identities"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_corrupt_prediction_probabilities_are_rejected(tmp_path):
    run_id = make_completed_run(tmp_path)
    archive = tmp_path / "preds" / f"{run_id}.npz"
    with np.load(archive, allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    values["probabilities"] = np.zeros((4, 4), dtype=np.float32)
    np.savez_compressed(archive, **values)
    metadata_path = tmp_path / "metadata" / f"{run_id}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["predictions_sha256"] = sha256_file(archive)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="do not sum to one"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_config_fingerprint_is_stable_for_mapping_order():
    assert config_fingerprint({"a": 1, "b": {"x": 2}}) == config_fingerprint(
        {"b": {"x": 2}, "a": 1}
    )


def test_unknown_commit_cannot_resume(tmp_path):
    with pytest.raises(RuntimeError, match="exact source commit"):
        validate_completed_run(tmp_path, "new_run", "unknown", "cfg123")



def test_unledgered_partial_artifacts_are_not_overwritten(tmp_path):
    (tmp_path / "checkpoints").mkdir(parents=True)
    (tmp_path / "checkpoints" / "unfinished.pt").write_bytes(b"partial checkpoint")
    with pytest.raises(RuntimeError, match="unledgered artifacts"):
        validate_completed_run(tmp_path, "unfinished", "abc123", "cfg123")


def test_unledgered_metadata_is_not_silently_ignored(tmp_path):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "interrupted.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unledgered artifacts"):
        validate_completed_run(tmp_path, "interrupted", "abc123", "cfg123")



def test_empty_ledger_does_not_hide_orphaned_run_files(tmp_path):
    pd.DataFrame(columns=["run_id", "git_commit", "config_sha256", "protocol"]).to_csv(
        tmp_path / "runs.csv", index=False
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "empty_ledger_run.pt").write_bytes(b"partial")
    with pytest.raises(RuntimeError, match="unledgered artifacts"):
        validate_completed_run(
            tmp_path, "empty_ledger_run", "abc123", "cfg123"
        )



def test_truncated_prediction_archive_is_not_safe_to_resume(tmp_path):
    run_id = make_completed_run(tmp_path)
    archive = tmp_path / "preds" / f"{run_id}.npz"
    with np.load(archive, allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    for key in ("y_true", "y_pred", "probabilities", "records", "samples", "subject_groups"):
        values[key] = values[key][:3]
    np.savez_compressed(archive, **values)
    metadata_path = tmp_path / "metadata" / f"{run_id}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["predictions_sha256"] = sha256_file(archive)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="contains 3 beat rows, expected 4"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_resume_rejects_metadata_without_expected_test_count(tmp_path):
    run_id = make_completed_run(tmp_path)
    path = tmp_path / "metadata" / f"{run_id}.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.pop("test_examples")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="expected test example count"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")



@pytest.mark.parametrize(
    "filename,metadata_key",
    [
        ("checkpoint", "checkpoint_sha256"),
        ("history", "history_sha256"),
        ("predictions", "predictions_sha256"),
    ],
)
def test_completed_run_rejects_artifact_hash_mismatch(tmp_path, filename, metadata_key):
    run_id = make_completed_run(tmp_path)
    if filename == "checkpoint":
        path = tmp_path / "checkpoints" / f"{run_id}.pt"
    elif filename == "history":
        path = tmp_path / "history" / f"{run_id}.csv"
    else:
        path = tmp_path / "preds" / f"{run_id}.npz"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(RuntimeError, match=f"{filename.capitalize()} artifact hash mismatch"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")


def test_completed_run_requires_all_three_artifact_hashes(tmp_path):
    run_id = make_completed_run(tmp_path)
    path = tmp_path / "metadata" / f"{run_id}.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.pop("predictions_sha256")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="lacks a valid predictions artifact hash"):
        validate_completed_run(tmp_path, run_id, "abc123", "cfg123")
