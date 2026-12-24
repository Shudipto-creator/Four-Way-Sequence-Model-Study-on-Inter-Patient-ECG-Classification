"""Fail-closed validation for safely resuming completed experiment runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


_LEDGER_FIELDS = {"run_id", "git_commit", "config_sha256", "protocol"}
_PREDICTION_FIELDS = {
    "y_true", "y_pred", "probabilities", "records", "samples", "subject_groups",
}


def config_fingerprint(config: dict) -> str:
    """Match the canonical configuration hash written by the experiment runner."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_completed_run(
    results_root: str | Path,
    run_id: str,
    expected_git_commit: str,
    expected_config_sha256: str,
    checkpoint_root: str | Path | None = None,
) -> bool:
    """Return True only if a ledger row and every required artifact match exactly.

    A missing run is safe to start. An existing but stale, duplicated, incomplete,
    or corrupt run raises instead of being silently skipped or overwritten.
    """
    if not run_id.strip():
        raise ValueError("run_id must not be empty")
    if not expected_git_commit or expected_git_commit == "unknown":
        raise RuntimeError("Cannot validate a resume without an exact source commit.")
    if not expected_config_sha256:
        raise RuntimeError("Cannot validate a resume without an exact configuration hash.")

    root = Path(results_root)
    checkpoint_dir = Path(checkpoint_root) if checkpoint_root is not None else root / "checkpoints"
    artifact_paths = {
        "metadata": root / "metadata" / f"{run_id}.json",
        "history": root / "history" / f"{run_id}.csv",
        "checkpoint": checkpoint_dir / f"{run_id}.pt",
        "predictions": root / "preds" / f"{run_id}.npz",
    }

    def reject_orphaned_artifacts() -> None:
        orphaned = [str(path) for path in artifact_paths.values() if path.exists()]
        if orphaned:
            raise RuntimeError(
                f"Run {run_id} has unledgered artifacts: {orphaned}. "
                "Inspect and preserve them before starting a replacement run."
            )

    ledger_path = root / "runs.csv"
    if not ledger_path.is_file():
        reject_orphaned_artifacts()
        return False

    ledger = pd.read_csv(ledger_path)
    missing_columns = _LEDGER_FIELDS - set(ledger.columns)
    if missing_columns:
        raise RuntimeError(
            f"Run ledger lacks provenance fields: {sorted(missing_columns)}"
        )
    if ledger.empty:
        return False

    selected = ledger.loc[ledger["run_id"].astype(str) == run_id]
    if selected.empty:
        reject_orphaned_artifacts()
        return False
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one ledger row for {run_id}, found {len(selected)}. "
            "Do not resume until the duplicate records are reconciled."
        )

    row = selected.iloc[0]
    mismatches = []
    if str(row["git_commit"]) != expected_git_commit:
        mismatches.append(
            f"source commit {row['git_commit']} != {expected_git_commit}"
        )
    if str(row["config_sha256"]) != expected_config_sha256:
        mismatches.append(
            f"configuration hash {row['config_sha256']} != {expected_config_sha256}"
        )
    if mismatches:
        raise RuntimeError(
            f"Refusing to skip stale run {run_id}: " + "; ".join(mismatches)
            + ". Preserve the old results and use a separate results directory "
            "for the revised experiment matrix."
        )

    metadata_path = artifact_paths["metadata"]
    if not metadata_path.is_file() or metadata_path.stat().st_size == 0:
        raise RuntimeError(f"Completed ledger row has no usable metadata: {metadata_path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid run metadata for {run_id}: {exc}") from exc

    for key, expected in (
        ("run_id", run_id),
        ("git_commit", expected_git_commit),
        ("config_sha256", expected_config_sha256),
    ):
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"Run metadata {key} does not match the current run identity for {run_id}."
            )
    if str(metadata.get("protocol", "")) != str(row["protocol"]):
        raise RuntimeError(f"Ledger and metadata protocol disagree for {run_id}.")

    checkpoint_path = Path(str(metadata.get("checkpoint", "")))
    history_path = Path(str(metadata.get("history", "")))
    if checkpoint_path.resolve() != artifact_paths["checkpoint"].resolve():
        raise RuntimeError(f"Metadata checkpoint path does not match configured checkpoint path for {run_id}.")
    if history_path.resolve() != artifact_paths["history"].resolve():
        raise RuntimeError(f"Metadata history path does not match the current results directory for {run_id}.")
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise RuntimeError(f"Completed ledger row has no usable checkpoint: {checkpoint_path}")
    if not history_path.is_file() or history_path.stat().st_size == 0:
        raise RuntimeError(f"Completed ledger row has no usable training history: {history_path}")
    if not artifact_paths["predictions"].is_file():
        raise RuntimeError(
            f"Completed ledger row has no prediction archive: {artifact_paths['predictions']}"
        )

    try:
        history = pd.read_csv(history_path)
    except Exception as exc:
        raise RuntimeError(f"Cannot read training history for {run_id}: {exc}") from exc
    if history.empty:
        raise RuntimeError(f"Training history is empty for {run_id}.")

    try:
        with np.load(artifact_paths["predictions"], allow_pickle=False) as archive:
            missing = _PREDICTION_FIELDS - set(archive.files)
            if missing:
                raise RuntimeError(
                    f"Prediction archive for {run_id} lacks fields: {sorted(missing)}"
                )
            y_true = np.asarray(archive["y_true"])
            y_pred = np.asarray(archive["y_pred"])
            probabilities = np.asarray(archive["probabilities"])
            records = np.asarray(archive["records"])
            samples = np.asarray(archive["samples"])
            subject_groups = np.asarray(archive["subject_groups"]).astype(str)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read prediction archive for {run_id}: {exc}") from exc

    if y_true.ndim != 1 or y_true.size == 0:
        raise RuntimeError(f"Prediction targets are empty or not one-dimensional for {run_id}.")
    n = y_true.size
    for name, values in (
        ("y_pred", y_pred), ("records", records), ("samples", samples),
        ("subject_groups", subject_groups),
    ):
        if values.ndim != 1 or values.shape != (n,):
            raise RuntimeError(
                f"Prediction field {name} has shape {values.shape}, expected ({n},)."
            )
    if probabilities.shape != (n, 4) or not np.isfinite(probabilities).all():
        raise RuntimeError(
            f"Prediction probabilities have invalid shape or values for {run_id}."
        )
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-3, atol=1e-4):
        raise RuntimeError(f"Prediction probabilities do not sum to one for {run_id}.")
    if y_true.dtype.kind not in "iu" or y_pred.dtype.kind not in "iu":
        raise RuntimeError(f"Prediction labels must be stored as integer arrays for {run_id}.")
    if np.any((y_true < 0) | (y_true > 3)) or np.any((y_pred < 0) | (y_pred > 3)):
        raise RuntimeError(f"Prediction labels fall outside the registered four-class task for {run_id}.")
    if records.dtype.kind not in "iu" or samples.dtype.kind not in "iu":
        raise RuntimeError(f"Beat record and sample IDs must be integer arrays for {run_id}.")
    if np.any(subject_groups == ""):
        raise RuntimeError(f"Prediction archive contains blank patient IDs for {run_id}.")

    identities = np.column_stack((records, samples))
    if np.unique(identities, axis=0).shape[0] != n:
        raise RuntimeError(f"Prediction archive contains duplicate beat identities for {run_id}.")
    for record in np.unique(records):
        if np.unique(subject_groups[records == record]).size != 1:
            raise RuntimeError(
                f"Record {int(record)} maps to multiple patient groups in {run_id}."
            )

    test_records = metadata.get("test_records")
    if not isinstance(test_records, list) or not test_records:
        raise RuntimeError(f"Run metadata lacks the fixed test record list for {run_id}.")
    if not set(records.astype(int).tolist()).issubset({int(v) for v in test_records}):
        raise RuntimeError(
            f"Prediction archive contains records outside the saved test split for {run_id}."
        )

    return True
