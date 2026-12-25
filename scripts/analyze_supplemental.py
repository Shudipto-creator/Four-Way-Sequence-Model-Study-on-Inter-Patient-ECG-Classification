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
    supplemental_context_keys,
    supplemental_reference_window,
    supplemental_root,
)
from ecgstudy.utils import sha256_file, utc_timestamp, write_json_atomic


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
    probabilities = np.asarray(data["probabilities"], dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("Supplemental prediction probabilities contain non finite values.")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("Supplemental prediction probabilities must lie in [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("Supplemental prediction probabilities must sum to one.")
    if data["records"].dtype.kind not in "iu" or data["samples"].dtype.kind not in "iu":
        raise ValueError("Supplemental record and sample identities must be integer arrays.")
    subject_groups = data["subject_groups"].astype(str)
    if np.any(np.char.strip(subject_groups) == "") or np.any(
        np.char.lower(np.char.strip(subject_groups)) == "nan"
    ):
        raise ValueError("Supplemental subject group identities must not be blank.")
    if np.unique(np.column_stack((data["records"], data["samples"])), axis=0).shape[0] != n:
        raise ValueError("Supplemental prediction archive contains duplicate beat identities.")
    if data["y_true"].dtype.kind not in "iu" or data["y_pred"].dtype.kind not in "iu":
        raise ValueError("Supplemental labels and predictions must be integer arrays.")
    if not np.isin(data["y_true"], (0, 1, 2, 3)).all() or not np.isin(
        data["y_pred"], (0, 1, 2, 3)
    ).all():
        raise ValueError("Supplemental predictions contain labels outside N/S/V/F.")
    if not np.array_equal(probabilities.argmax(axis=1), data["y_pred"]):
        raise ValueError("Saved predictions do not match the stored probability argmax.")
    return data





def validate_profile_artifacts(
    profile_csv: Path,
    profile_json: Path,
    context: dict,
) -> pd.DataFrame:
    """Validate complete validation-only timing and MAC evidence for this revision."""
    if not profile_csv.is_file() or not profile_json.is_file():
        raise FileNotFoundError("Supplemental inference profile CSV and JSON are both required.")
    metadata = json.loads(profile_json.read_text(encoding="utf-8"))
    expected_metadata = {
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "data_split": "validation",
        "seed": int(context["seeds"][0]),
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"Supplemental profile metadata has invalid {key}: "
                f"{metadata.get(key)!r}, expected {expected!r}."
            )

    frame = pd.read_csv(profile_csv)
    required = {
        "model", "window_s", "context_behavior", "reference_window_s",
        "batch_size", "seed", "latency_ms_median",
        "latency_ms_iqr", "peak_allocated_mb", "macs_per_batch",
        "macs_per_example", "parameters", "git_commit", "mac_operator_scope",
        "data_split",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Supplemental profile CSV is missing fields: {sorted(missing)}")
    if sha256_file(profile_csv) != metadata.get("csv_sha256"):
        raise RuntimeError("Supplemental profile CSV hash does not match its metadata.")
    if int(metadata.get("rows", -1)) != len(frame):
        raise ValueError("Supplemental profile row count does not match its metadata.")
    if metadata.get("mac_counter") != "torch forward hooks on Conv1d and Linear modules":
        raise ValueError("Supplemental profile MAC counter description is missing or unsupported.")
    if set(frame["git_commit"].astype(str)) != {context["git_commit"]}:
        raise RuntimeError("Supplemental profile contains a stale source revision.")
    if set(frame["data_split"].astype(str)) != {"validation"}:
        raise ValueError("Supplemental inference profiling must use validation data only.")
    if set(pd.to_numeric(frame["seed"], errors="raise").astype(int)) != {
        int(context["seeds"][0])
    }:
        raise ValueError("Supplemental profiling seed does not match the registered profile seed.")

    expected_contexts = {
        model: list(supplemental_context_keys(context, model))
        for model in context["models"]
    }
    if metadata.get("contexts_by_model") != expected_contexts:
        raise RuntimeError("Supplemental profile context metadata does not match the registered model inputs.")
    expected = {
        (model, context_key, batch)
        for model in context["models"]
        for context_key in expected_contexts[model]
        for batch in (1, 32)
    }
    observed = {
        (str(row.model), str(row.window_s), int(row.batch_size))
        for row in frame.itertuples(index=False)
    }
    if observed != expected or len(frame) != len(expected):
        raise ValueError("Supplemental inference profile is incomplete, duplicated, or unexpected.")

    for column in ("latency_ms_median", "latency_ms_iqr", "macs_per_batch", "macs_per_example", "parameters"):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Supplemental profile contains non finite {column} values.")
        if column == "latency_ms_iqr":
            if np.any(values < 0):
                raise ValueError("Supplemental profile latency IQR cannot be negative.")
        elif np.any(values <= 0):
            raise ValueError(f"Supplemental profile {column} values must be positive.")

    if metadata.get("hardware", {}).get("gpu", "CPU") != "CPU":
        peak = pd.to_numeric(frame["peak_allocated_mb"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(peak).all() or np.any(peak <= 0):
            raise ValueError("GPU supplemental profiling must report positive peak allocated memory.")
    for row in frame.itertuples(index=False):
        expected_behavior = (
            "context_invariant"
            if str(row.window_s) == "context_independent"
            else "context_dependent"
        )
        expected_reference_window = supplemental_reference_window(
            context, str(row.model), str(row.window_s)
        )
        if str(row.context_behavior) != expected_behavior:
            raise ValueError("Supplemental profile context behavior is inconsistent.")
        if float(row.reference_window_s) != expected_reference_window:
            raise ValueError("Supplemental profile reference window is inconsistent.")
    scope = frame["mac_operator_scope"].astype(str)
    if not scope.eq(str(metadata.get("mac_operator_scope", ""))).all():
        raise ValueError("Supplemental profile rows do not match the declared MAC operator scope.")
    return frame


def validate_metadata_and_prediction(
    row,
    metadata: dict,
    archive: dict[str, np.ndarray],
    context: dict,
    expected_model: str,
) -> None:
    """Cross check the run ledger, metadata, capacity gate and prediction identities."""
    run_id = str(row.run_id)
    context_key = str(row.window_s)
    expected_window = (
        None if context_key == "context_independent" else float(context_key)
    )
    expected_context_behavior = (
        "context_invariant"
        if context_key == "context_independent"
        else "context_dependent"
    )
    reference_window = supplemental_reference_window(
        context, expected_model, context_key
    )
    expected_values = {
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "run_id": run_id,
        "protocol": context["protocol"],
        "model": expected_model,
        "context_key": context_key,
        "window_seconds": expected_window,
        "context_behavior": expected_context_behavior,
        "training_reference_window_seconds": reference_window,
        "seed": int(row.seed),
    }
    for key, expected in expected_values.items():
        observed = metadata.get(key)
        if key == "window_seconds":
            matches = observed is None if expected is None else (
                observed is not None and float(observed) == expected
            )
        elif key == "training_reference_window_seconds":
            try:
                matches = float(observed) == expected
            except (TypeError, ValueError):
                matches = False
        elif key == "seed":
            matches = isinstance(observed, (int, np.integer)) and not isinstance(observed, bool) and int(observed) == expected
        else:
            matches = observed == expected
        if not matches:
            raise RuntimeError(
                f"Supplemental metadata for {run_id} has invalid {key}: "
                f"{observed!r}, expected {expected!r}."
            )

    capacity = read_supplemental_gate(context, "G2_capacity")["models"][expected_model]
    if metadata.get("parameter_capacity") != capacity:
        raise RuntimeError(f"Supplemental capacity metadata differs from G2 for {run_id}.")
    if int(row.params) != int(capacity["trainable_parameters"]):
        raise RuntimeError(f"Supplemental ledger parameter count differs from G2 for {run_id}.")
    expected_display = str(capacity["model_name"])
    if str(row.model_display_name) != expected_display:
        raise RuntimeError(f"Supplemental ledger display model name is wrong for {run_id}.")
    if metadata.get("model_name") != expected_display:
        raise RuntimeError(f"Supplemental metadata display model name is wrong for {run_id}.")

    input_mode = metadata.get("input_mode", {})
    expected_mode = {
        "waveform": bool(capacity["uses_waveform"]),
        "rr_features": bool(capacity["uses_rr_features"]),
        "waveform_loaded": bool(capacity["uses_waveform"]),
    }
    if input_mode != expected_mode:
        raise RuntimeError(f"Supplemental input mode metadata is wrong for {run_id}.")
    if str(row.context_behavior) != expected_context_behavior:
        raise RuntimeError(f"Supplemental ledger context behavior is wrong for {run_id}.")

    rr_metadata_digest = sha256_file(context["rr_metadata_path"])
    if metadata.get("rr_feature_metadata_sha256") != rr_metadata_digest:
        raise RuntimeError(f"Supplemental RR metadata hash is wrong for {run_id}.")
    expected_rr_files = (
        {
            split: context["rr_metadata"]["split_artifacts"][split]["sha256"]
            for split in ("train", "validation", "test")
        }
        if capacity["uses_rr_features"] else {}
    )
    if metadata.get("rr_feature_files") != expected_rr_files:
        raise RuntimeError(f"Supplemental RR feature file provenance is wrong for {run_id}.")
    expected_deployment = (
        context["rr_metadata"]["deployment_status"]
        if capacity["uses_rr_features"] else "not_used"
    )
    if metadata.get("rr_deployment_status") != expected_deployment:
        raise RuntimeError(f"Supplemental RR deployment status is wrong for {run_id}.")

    n = int(metadata.get("test_examples", -1))
    if n < 1 or archive["y_true"].size != n:
        raise ValueError(f"Supplemental prediction count does not match metadata for {run_id}.")
    expected_support = {
        name: int(np.count_nonzero(archive["y_true"] == index))
        for index, name in enumerate(context["primary_classes"])
    }
    if metadata.get("test_support") != expected_support:
        raise ValueError(f"Supplemental test support metadata is wrong for {run_id}.")
    for name, value in expected_support.items():
        ledger_value = int(getattr(row, f"support_{name}"))
        if ledger_value != value:
            raise ValueError(f"Supplemental ledger test support for {name} is wrong for {run_id}.")


def prediction_context_key(context: dict, model_name: str, waveform_window: float) -> str:
    """Resolve the prediction archive key for a waveform context comparison."""
    if model_name in context["context_independent_models"]:
        return "context_independent"
    return format(float(waveform_window), "g")


def validate_identity_matrix(
    identity_reference: dict,
    context: dict,
) -> None:
    """Require exact target beat identity consistency across all fitted contexts."""
    models = tuple(context["models"])
    waveform_windows = tuple(context["windows_seconds"])
    reference = identity_reference[(models[0], format(float(waveform_windows[0]), "g"))]
    for model_name in models:
        for context_key in supplemental_context_keys(context, model_name):
            candidate = identity_reference[(model_name, context_key)]
            for field in ("y_true", "records", "samples", "subject_groups"):
                if not np.array_equal(reference[field], candidate[field]):
                    raise ValueError(
                        f"Test beat identity differs across model or context "
                        f"({context_key}, {field})."
                    )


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
        (model, context_key, int(seed))
        for model in context["models"]
        for context_key in supplemental_context_keys(context, model)
        for seed in context["seeds"]
    }
    observed_runs = {
        (str(row.model), str(row.window_s), int(row.seed))
        for row in ledger.itertuples(index=False)
    }
    if observed_runs != expected_runs or len(ledger) != len(expected_runs):
        raise ValueError(
            "Supplemental ledger is not the complete context aware three model, "
            "five seed run matrix."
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
        archive = _load_predictions(root / "preds" / f"{run_id}.npz")
        validate_metadata_and_prediction(
            row, metadata, archive, context, str(row.model)
        )
        key = (str(row.model), str(row.window_s))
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

    validate_identity_matrix(identity_reference, context)

    summary_rows = []
    metric_columns = (
        "test_macro_f1_4",
        "f1_N", "f1_S", "f1_V", "f1_F",
        "prec_N", "prec_S", "prec_V", "prec_F",
        "rec_N", "rec_S", "rec_V", "rec_F",
        "train_time_s", "epoch_time_s", "train_throughput_sps",
    )
    profile = validate_profile_artifacts(
        profile_path,
        root / "profiling" / "inference.json",
        context,
    )

    for model_name in context["models"]:
        for context_key in supplemental_context_keys(context, model_name):
            selected = ledger.loc[
                (ledger["model"] == model_name)
                & (ledger["window_s"].astype(str) == context_key)
            ].sort_values("seed")
            row = {
                "model": model_name,
                "window_s": context_key,
                "context_behavior": (
                    "context_invariant"
                    if context_key == "context_independent"
                    else "context_dependent"
                ),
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
                    & (profile["window_s"].astype(str) == context_key)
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
        context_key = format(float(window), "g")
        identity = identity_reference[("multiscale_cnn", context_key)]
        y_true = identity["y_true"].astype(np.int64)
        groups = identity["subject_groups"].astype(str)
        for pair_index, (model_a, model_b, rationale) in enumerate(PAIRWISE_COMPARISONS):
            result = cluster_seed_bootstrap_paired_macro_f1(
                y_true,
                predictions[
                    (model_a, prediction_context_key(context, model_a, window))
                ],
                predictions[
                    (model_b, prediction_context_key(context, model_b, window))
                ],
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
                "model_a_context_key": (
                    "context_independent"
                    if model_a in context["context_independent_models"]
                    else context_key
                ),
                "model_b_context_key": (
                    "context_independent"
                    if model_b in context["context_independent_models"]
                    else context_key
                ),
                "rr_only_predictions_reused": (
                    model_a == "rr_only" or model_b == "rr_only"
                ),
                "model_b": model_b,
                "rationale": rationale,
                **result,
                "status": "exploratory_only",
                "multiplicity_adjustment": "none",
                "note": (
                    "Architecture and capacity differ. This paired crossed bootstrap is "
                    "descriptive and does not establish a confirmatory superiority claim. "
                    + (
                        "The RR-only prediction archive is reused across waveform contexts; "
                        "these repeated contrasts are dependent."
                        if model_a == "rr_only" or model_b == "rr_only"
                        else ""
                    )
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
        "fitted_contexts_by_model": {
            name: list(supplemental_context_keys(context, name))
            for name in context["models"]
        },
        "unique_fitted_runs_expected": sum(
            len(supplemental_context_keys(context, name)) * len(context["seeds"])
            for name in context["models"]
        ),
        "rr_only_predictions_reused_across_waveform_contexts": True,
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
