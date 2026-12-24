"""Reproducibility, provenance, and result-ledger utilities."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


RUN_COLUMNS = [
    "run_id", "timestamp", "git_commit", "protocol", "dataset", "task",
    "model", "variant", "window_s", "sampling_rate_hz", "length_samples",
    "tokens", "patch", "seed", "lr", "effective_batch", "params",
    "epochs_run", "best_epoch", "val_macro_f1", "val_primary_metric", "test_macro_f1_4",
    "test_macro_f1_5", "test_primary_metric", "f1_N", "f1_S", "f1_V",
    "f1_F", "f1_Q",
    "prec_N", "rec_N", "prec_S", "rec_S", "prec_V", "rec_V",
    "prec_F", "rec_F", "prec_Q", "rec_Q",
    "support_N", "support_S", "support_V", "support_F", "support_Q",
    "test_auroc", "train_time_s", "epoch_time_s", "train_epoch_time_s",
    "train_samples_per_epoch", "train_throughput_sps",
    "gpu", "precision_mode", "mamba_impl",
    "attn_impl", "epoch_cap_N", "config_sha256", "notes",
]

EFFICIENCY_COLUMNS = [
    "model", "attn_backend", "mode", "length_samples", "tokens", "batch",
    "latency_ms_median", "latency_ms_iqr", "peak_mem_mb", "oom", "status",
    "skip_reason", "mamba_impl", "gpu", "timestamp", "git_commit",
]

PROBE_COLUMNS = [
    "run_id", "model", "variant", "protocol", "d_beats", "seed", "n_test",
    "accuracy", "ci_low", "ci_high", "trained_max_d",
    "distance_seen_in_train", "train_distances", "test_distances",
    "attn_impl", "mamba_impl", "gpu", "config_sha256", "predictions_file",
    "timestamp", "git_commit",
]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy, CPU, and CUDA random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Seed DataLoader workers from the PyTorch worker seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_commit() -> str:
    """Return the exact source revision, including archive based Colab runs."""
    override = os.environ.get("ECGSTUDY_GIT_COMMIT", "").strip()
    if override:
        return override
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True, timeout=3,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def get_hardware_info() -> dict[str, str]:
    """Collect runtime details required to interpret performance measurements."""
    info = {
        "python": os.sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda or "unavailable",
        "gpu": "CPU",
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    return info


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError("Configuration root must be a mapping")
    return value


def write_json_atomic(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, delete=False
    ) as handle:
        json.dump(value, handle, indent=2, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(target)


def append_csv_row(
    path: str | Path, row: dict[str, Any], fieldnames: Iterable[str]
) -> None:
    """Append one row while keeping an explicit, stable CSV schema."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = list(fieldnames)
    unknown = set(row) - set(columns)
    if unknown:
        raise ValueError(
            f"Row has fields outside the declared schema: {sorted(unknown)}"
        )
    exists = target.exists() and target.stat().st_size > 0
    if exists:
        with target.open("r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != columns:
            raise ValueError(
                f"CSV schema mismatch in {target}. "
                f"Found {header}, expected {columns}. "
                "Do not append to a ledger with a different schema."
            )
    with target.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="raise"
        )
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in columns})


def _upgrade_ledger_schema(path: Path, columns: list[str]) -> None:
    """Upgrade a compatible older ledger without discarding any stored values."""
    if not path.is_file() or path.stat().st_size == 0:
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(columns)
        return

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        old_columns = reader.fieldnames or []
        rows = list(reader)

    if len(old_columns) != len(set(old_columns)):
        raise ValueError(f"Duplicate CSV column names in {path}: {old_columns}")
    unknown = set(old_columns) - set(columns)
    if unknown:
        raise ValueError(
            f"Cannot migrate {path}; it contains unrecognized columns: {sorted(unknown)}. "
            "Preserve the file and resolve the schema manually."
        )
    if old_columns == columns:
        return

    backup = path.with_name(path.name + ".pre_schema_migration.bak")
    if not backup.exists():
        shutil.copy2(path, backup)

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
        temporary = Path(handle.name)
    temporary.replace(path)


def init_result_ledgers(results_dir: str | Path) -> None:
    """Create or safely upgrade result CSVs. Empty headers are not evidence."""
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    ledgers = {
        "runs.csv": RUN_COLUMNS,
        "efficiency.csv": EFFICIENCY_COLUMNS,
        "probe.csv": PROBE_COLUMNS,
    }
    for filename, columns in ledgers.items():
        _upgrade_ledger_schema(root / filename, columns)


def load_config_with_overrides(
    base_path: str | Path, override_path: str | Path | None = None
):
    """Load YAML config and recursively apply an experiment override."""
    base = load_yaml(base_path)
    if override_path is None:
        return base
    override = load_yaml(override_path)

    def merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
        merged = dict(left)
        for key, value in right.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    return merge(base, override)



def validate_artifact_revision(
    frame,
    artifact_name: str,
    expected_commit: str | None = None,
    expected_config_sha256: str | None = None,
):
    """Reject evidence from a different source revision or configuration."""
    if frame is None or frame.empty:
        return frame
    commit = expected_commit or get_git_commit()
    if not commit or commit == "unknown":
        raise RuntimeError(
            f"Cannot validate {artifact_name} without an exact source revision."
        )
    if "git_commit" not in frame.columns:
        raise RuntimeError(
            f"{artifact_name} lacks git_commit provenance. Refusing to analyze it."
        )
    revisions = set(frame["git_commit"].dropna().astype(str))
    if revisions != {commit}:
        raise RuntimeError(
            f"{artifact_name} mixes or uses a stale source revision: {sorted(revisions)}. "
            "Use a separate results directory for each research code revision."
        )
    if expected_config_sha256 is not None:
        if "config_sha256" not in frame.columns:
            raise RuntimeError(
                f"{artifact_name} lacks config_sha256 provenance. Refusing to analyze it."
            )
        hashes = set(frame["config_sha256"].dropna().astype(str))
        if hashes != {expected_config_sha256}:
            raise RuntimeError(
                f"{artifact_name} contains an unexpected configuration hash: {sorted(hashes)}."
            )
    return frame
