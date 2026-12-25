import json

import numpy as np
import pandas as pd
import pytest

from ecgstudy.resume import validate_completed_ptbxl_run


def make_ptbxl_run(root, commit="commit-a", config_hash="config-a"):
    run_id = "ptbxl_bilstm_100hz_seed0"
    metadata_dir = root / "metadata"
    history_dir = root / "history"
    predictions_dir = root / "preds"
    checkpoints_dir = root / "checkpoints"
    for folder in (metadata_dir, history_dir, predictions_dir, checkpoints_dir):
        folder.mkdir(parents=True, exist_ok=True)

    checkpoint = checkpoints_dir / f"{run_id}.pt"
    checkpoint.write_bytes(b"checkpoint")
    history = history_dir / f"{run_id}.csv"
    pd.DataFrame({"epoch": [1, 2], "val_macro_auroc": [0.6, 0.7]}).to_csv(
        history, index=False
    )
    predictions = predictions_dir / f"{run_id}.npz"
    ecg_ids = np.asarray(["id-a", "id-b"])
    np.savez_compressed(
        predictions,
        y_true=np.asarray([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=np.float32),
        probabilities=np.asarray([[0.8, 0.2, 0.1, 0.3, 0.2], [0.1, 0.7, 0.2, 0.3, 0.1]], dtype=np.float32),
        thresholds=np.full(5, 0.5, dtype=np.float32),
        ecg_ids=ecg_ids,
    )
    metadata = {
        "run_id": run_id, "git_commit": commit, "config_sha256": config_hash,
        "dataset": "PTB-XL", "protocol": "ptbxl_strat_fold",
        "checkpoint": str(checkpoint), "history": str(history),
        "predictions": str(predictions), "test_ecg_ids": ecg_ids.tolist(),
    }
    (metadata_dir / f"{run_id}.json").write_text(json.dumps(metadata), encoding="utf-8")
    pd.DataFrame([{
        "run_id": run_id, "git_commit": commit, "config_sha256": config_hash,
        "protocol": "ptbxl_strat_fold", "dataset": "PTB-XL",
    }]).to_csv(root / "runs.csv", index=False)
    return run_id, predictions


def test_valid_current_ptbxl_run_is_safe_to_skip(tmp_path):
    run_id, _ = make_ptbxl_run(tmp_path)
    assert validate_completed_ptbxl_run(tmp_path, run_id, "commit-a", "config-a")


@pytest.mark.parametrize(
    ("commit", "config_hash", "message"),
    [
        ("old-commit", "config-a", "source commit mismatch"),
        ("commit-a", "old-config", "configuration hash mismatch"),
    ],
)
def test_stale_ptbxl_run_is_not_skipped(tmp_path, commit, config_hash, message):
    run_id, _ = make_ptbxl_run(tmp_path, commit, config_hash)
    with pytest.raises(RuntimeError, match=message):
        validate_completed_ptbxl_run(tmp_path, run_id, "commit-a", "config-a")


def test_ptbxl_resume_rejects_prediction_ids_that_disagree_with_metadata(tmp_path):
    run_id, predictions = make_ptbxl_run(tmp_path)
    with np.load(predictions, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["ecg_ids"] = np.asarray(["id-b", "id-a"])
    np.savez_compressed(predictions, **arrays)
    with pytest.raises(RuntimeError, match="differ from metadata"):
        validate_completed_ptbxl_run(tmp_path, run_id, "commit-a", "config-a")


def test_ptbxl_resume_rejects_missing_checkpoint(tmp_path):
    run_id, _ = make_ptbxl_run(tmp_path)
    (tmp_path / "checkpoints" / f"{run_id}.pt").unlink()
    with pytest.raises(RuntimeError, match="no usable checkpoint"):
        validate_completed_ptbxl_run(tmp_path, run_id, "commit-a", "config-a")
