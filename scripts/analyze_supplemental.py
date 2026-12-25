"""Summarize supplemental runs and paired crossed patient/seed comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.stats import cluster_seed_bootstrap_paired_macro_f1
from ecgstudy.supplemental import (
    load_supplemental_context,
    read_supplemental_gate,
    supplemental_root,
)
from ecgstudy.utils import utc_timestamp, write_json_atomic


PAIRWISE_COMPARISONS = (
    ("multiscale_cnn_rr", "multiscale_cnn", "incremental RR input comparison"),
    ("multiscale_cnn", "rr_only", "waveform only versus RR only comparison"),
    ("multiscale_cnn_rr", "rr_only", "combined input versus RR only comparison"),
)


def _load_predictions(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Supplemental prediction archive is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "y_true", "y_pred", "probabilities", "records", "samples", "subject_groups"
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Prediction archive is missing fields: {sorted(missing)}")
        data = {key: np.asarray(archive[key]) for key in required}
    n = data["y_true"].size
    for key in ("y_pred", "records", "samples", "subject_groups"):
        if data[key].shape != (n,):
            raise ValueError(f"Prediction archive field {key} is not aligned.")
    if data["probabilities"].shape != (n, 4):
        raise ValueError("Supplemental prediction probabilities must have shape [N, 4].")
    if not np.isfinite(data["probabilities"]).all():
        raise ValueError("Supplemental prediction probabilities contain non finite values.")
    if np.unique(np.column_stack((data["records"], data["samples"])), axis=0).shape[0] != n:
        raise ValueError("Supplemental prediction archive contains duplicate beat identities.")
    if not np.isin(data["y_true"], (0, 1, 2, 3)).all() or not np.isin(
        data["y_pred"], (0, 1, 2, 3)
    ).all():
        raise ValueError("Supplemental predictions contain labels outside N/S/V/F.")
    return data


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity")
    read_supplemental_gate(context, "G3_overfit")
    read_supplemental_gate(
        context, "G4_approval",
        expected_status="approved_after_measured_budget_review",
    )

    root = supplemental_root(context["base_config"])
    ledger_path = root / "runs.csv"
    profile_path = root / "profiling" / "inference.csv"
    if not ledger_path.is_file():
        raise FileNotFoundError("Supplemental run ledger is missing.")
    if not profile_path.is_file():
        raise FileNotFoundError("Supplemental inference profile is missing. Run profile_supplemental.py.")

    ledger = pd.read_csv(ledger_path)
    required_columns = {
        "run_id", "git_commit", "base_config_sha256", "supplemental_config_sha256",
        "model", "window_s", "seed", "test_macro_f1_4", "params", "train_time_s",
    }
    missing_columns = required_columns - set(ledger.columns)
    if missing_columns:
        raise ValueError(f"Supplemental ledger is missing fields: {sorted(missing_columns)}")
    if ledger["run_id"].duplicated().any():
        raise ValueError("Supplemental ledger contains duplicate run IDs.")
    if set(ledger["git_commit"].astype(str)) != {context["git_commit"]}:
        raise RuntimeError("Supplemental ledger includes a stale source revision.")
    if set(ledger["base_config_sha256"].astype(str)) != {context["base_config_sha256"]}:
        raise RuntimeError("Supplemental ledger includes a stale base configuration.")
    if set(ledger["supplemental_config_sha256"].astype(str)) != {
        context["supplemental_config_sha256"]
    }:
        raise RuntimeError("Supplemental ledger includes a stale supplemental configuration.")

    expected_runs = {
        (model, float(window), int(seed))
        for model in context["models"]
        for window in context["windows_seconds"]
        for seed in context["seeds"]
    }
    observed_runs = {
        (str(row.model), float(row.window_s), int(row.seed))
        for row in ledger.itertuples(index=False)
    }
    if observed_runs != expected_runs or len(ledger) != len(expected_runs):
        raise ValueError(
            "Supplemental ledger is not the complete three model, four context, five seed matrix."
        )

    predictions = {}
    identity_reference = {}
    for row in ledger.itertuples(index=False):
        run_id = str(row.run_id)
        metadata_path = root / "metadata" / f"{run_id}.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Supplemental metadata missing for {run_id}.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, expected in (
            ("git_commit", context["git_commit"]),
            ("base_config_sha256", context["base_config_sha256"]),
            ("supplemental_config_sha256", context["supplemental_config_sha256"]),
            ("run_id", run_id),
            ("protocol", context["protocol"]),
        ):
            if metadata.get(key) != expected:
                raise RuntimeError(f"Supplemental metadata for {run_id} has invalid {key}.")
        if int(metadata.get("test_examples", -1)) < 1:
            raise ValueError(f"Supplemental metadata has invalid test count for {run_id}.")
        archive = _load_predictions(root / "preds" / f"{run_id}.npz")
        if archive["y_true"].size != int(metadata["test_examples"]):
            raise ValueError(f"Prediction count does not match metadata for {run_id}.")
        key = (str(row.model), float(row.window_s))
        seed = int(row.seed)
        if key not in predictions:
            predictions[key] = {}
            identity_reference[key] = {
                field: archive[field].copy()
                for field in ("y_true", "records", "samples", "subject_groups")
            }
        else:
            for field in ("y_true", "records", "samples", "subject_groups"):
                if not np.array_equal(identity_reference[key][field], archive[field]):
                    raise ValueError(
                        f"Beat identities differ across seeds for {row.model} at {row.window_s}s."
                    )
        predictions[key][seed] = archive["y_pred"]

    # Compare identities across all three supplemental models at every context.
    for window in context["windows_seconds"]:
        reference = identity_reference[("multiscale_cnn", float(window))]
        for model_name in context["models"]:
            candidate = identity_reference[(model_name, float(window))]
            for field in ("y_true", "records", "samples", "subject_groups"):
                if not np.array_equal(reference[field], candidate[field]):
                    raise ValueError(
                        f"Test beat identity differs across models at {window:g}s ({field})."
                    )

    summary_rows = []
    metric_columns = (
        "test_macro_f1_4",
        "f1_N", "f1_S", "f1_V", "f1_F",
        "prec_N", "prec_S", "prec_V", "prec_F",
        "rec_N", "rec_S", "rec_V", "rec_F",
        "train_time_s", "epoch_time_s", "train_throughput_sps",
    )
    profile = pd.read_csv(profile_path)
    required_profile = {
        "model", "window_s", "batch_size", "latency_ms_median",
        "latency_ms_iqr", "peak_allocated_mb", "macs_per_example",
    }
    if required_profile - set(profile.columns):
        raise ValueError("Supplemental inference profile schema is incomplete.")
    profile = profile.loc[profile["git_commit"].astype(str) == context["git_commit"]]
    expected_profiles = {
        (model, float(window), batch)
        for model in context["models"]
        for window in context["windows_seconds"]
        for batch in (1, 32)
    }
    actual_profiles = {
        (str(row.model), float(row.window_s), int(row.batch_size))
        for row in profile.itertuples(index=False)
    }
    if actual_profiles != expected_profiles or len(profile) != len(expected_profiles):
        raise ValueError("Supplemental inference profile is incomplete or duplicated.")

    for model_name in context["models"]:
        for window in context["windows_seconds"]:
            selected = ledger.loc[
                (ledger["model"] == model_name)
                & (pd.to_numeric(ledger["window_s"]) == float(window))
            ].sort_values("seed")
            row = {
                "model": model_name,
                "window_s": float(window),
                "n_seeds": len(selected),
                "params": int(selected["params"].iloc[0]),
                "exploratory_status": "descriptive_only",
            }
            for metric in metric_columns:
                values = pd.to_numeric(selected[metric], errors="coerce").to_numpy(dtype=float)
                row[f"{metric}_mean"] = float(np.nanmean(values))
                row[f"{metric}_sd"] = (
                    float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else float("nan")
                )
            for batch_size in (1, 32):
                profiled = profile.loc[
                    (profile["model"] == model_name)
                    & (pd.to_numeric(profile["window_s"]) == float(window))
                    & (profile["batch_size"] == batch_size)
                ]
                row[f"latency_ms_median_batch{batch_size}"] = float(
                    profiled["latency_ms_median"].iloc[0]
                )
                row[f"latency_ms_iqr_batch{batch_size}"] = float(
                    profiled["latency_ms_iqr"].iloc[0]
                )
                row[f"macs_per_example_batch{batch_size}"] = float(
                    profiled["macs_per_example"].iloc[0]
                )
                row[f"peak_allocated_mb_batch{batch_size}"] = (
                    float(profiled["peak_allocated_mb"].iloc[0])
                    if pd.notna(profiled["peak_allocated_mb"].iloc[0]) else float("nan")
                )
            summary_rows.append(row)

    comparisons = []
    bootstrap_resamples = int(
        context["base_config"]["evaluation"].get("bootstrap_resamples", 2000)
    )
    for window_index, window in enumerate(context["windows_seconds"]):
        identity = identity_reference[("multiscale_cnn", float(window))]
        y_true = identity["y_true"].astype(np.int64)
        groups = identity["subject_groups"].astype(str)
        for pair_index, (model_a, model_b, rationale) in enumerate(PAIRWISE_COMPARISONS):
            result = cluster_seed_bootstrap_paired_macro_f1(
                y_true,
                predictions[(model_a, float(window))],
                predictions[(model_b, float(window))],
                groups,
                labels=(0, 1, 2, 3),
                n_resamples=bootstrap_resamples,
                confidence=float(context["base_config"]["evaluation"].get(
                    "confidence_level", 0.95
                )),
                seed=91000 + window_index * 100 + pair_index,
            )
            comparisons.append({
                "window_s": float(window),
                "model_a": model_a,
                "model_b": model_b,
                "rationale": rationale,
                **result,
                "status": "exploratory_only",
                "multiplicity_adjustment": "none",
                "note": (
                    "Architecture and capacity differ. This paired crossed bootstrap is "
                    "descriptive and does not establish a confirmatory superiority claim."
                ),
            })

    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_frame = pd.DataFrame(summary_rows)
    comparisons_frame = pd.DataFrame(comparisons)
    _atomic_csv(summary_frame, analysis_dir / "summary_by_model_window.csv")
    _atomic_csv(comparisons_frame, analysis_dir / "paired_comparisons.csv")
    write_json_atomic(analysis_dir / "summary.json", {
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "timestamp": utc_timestamp(),
        "protocol": context["protocol"],
        "models": list(context["models"]),
        "windows_seconds": list(context["windows_seconds"]),
        "seeds": list(context["seeds"]),
        "class_names": list(context["primary_classes"]),
        "analysis_status": "exploratory_only",
        "paired_interval_type": "paired crossed patient and training-seed percentile bootstrap",
        "multiplicity_adjustment": "none",
        "profile_data_split": "validation",
        "profile_metric_scope": (
            "Conv1d and Linear MACs only, plus measured inference latency and peak memory."
        ),
        "interpretation": (
            "Supplemental baselines were required as benchmark controls. Their pairwise "
            "differences are exploratory and do not alter H1, H2, H5(a) or H5(c)."
        ),
    })
    print({
        "summary": str(analysis_dir / "summary_by_model_window.csv"),
        "comparisons": str(analysis_dir / "paired_comparisons.csv"),
        "analysis_status": "exploratory_only",
    })


if __name__ == "__main__":
    main()
