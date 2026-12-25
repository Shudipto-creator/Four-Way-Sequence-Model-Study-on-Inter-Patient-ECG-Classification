"""Analyze supplemental controls with exact beat identity and crossed patient and seed intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.stats import cluster_seed_bootstrap_paired_macro_f1, verify_prediction_alignment
from ecgstudy.supplemental import (
    load_supplemental_context,
    read_supplemental_gate,
    read_supplemental_g4_approval,
    supplemental_root,
    validate_supplemental_learning_rate_payload,
)
from ecgstudy.utils import sha256_file, utc_timestamp, write_json_atomic


PRIMARY_MODELS = ("bilstm", "transformer", "mamba", "hybrid")
WAVEFORM_MODELS = ("multiscale_cnn", "multiscale_cnn_rr")


def _primary_run_id(model, window, seed, protocol):
    return f"mitbih_{model}_{window:g}s_seed{seed}_{protocol}_full"


def _supplemental_run_id(model, window, seed, protocol):
    label = "context_independent" if model == "rr_only" else f"{window:g}s"
    return f"supplemental_{model}_{label}_seed{seed}_{protocol}"


def _load_npz(path):
    if not path.is_file():
        raise FileNotFoundError(f"Prediction archive is missing: {path}")
    required = {"y_true", "y_pred", "records", "samples", "subject_groups"}
    with np.load(path, allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Prediction archive is missing fields: {sorted(missing)}")
        return {key: np.asarray(archive[key]) for key in required}


def _read_metadata(path, context):
    if not path.is_file():
        raise FileNotFoundError(f"Run metadata is missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("git_commit") != context["git_commit"]:
        raise RuntimeError(f"Run metadata belongs to a different source revision: {path}")
    if data.get("protocol") != context["protocol"]:
        raise RuntimeError(f"Run metadata has the wrong protocol: {path}")
    classes = tuple(
        data.get("primary_classes")
        or data.get("config", {}).get("data", {}).get("mitbih", {}).get("primary_classes", ())
    )
    if classes != context["primary_classes"]:
        raise RuntimeError(f"Run metadata has the wrong class order: {path}")
    return data


def _verify_primary_artifact_hash(run_id: str, label: str, path: Path, metadata: dict, field: str) -> None:
    expected_hash = metadata.get(field)
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(character not in "0123456789abcdef" for character in expected_hash)
    ):
        raise RuntimeError(
            f"Primary run {run_id} lacks a valid {label} artifact hash."
        )
    if not path.is_file() or sha256_file(path) != expected_hash:
        raise RuntimeError(
            f"Primary {label} artifact hash mismatch for {run_id}: {path}"
        )


def _load_primary(context, model, window, seed):
    run_id = _primary_run_id(model, window, seed, context["protocol"])
    root = Path(context["base_config"]["paths"]["results"])
    metadata = _read_metadata(root / "metadata" / f"{run_id}.json", context)
    if metadata.get("run_id") != run_id:
        raise RuntimeError(f"Primary run metadata does not match {run_id}")
    if metadata.get("base_config_sha256") != context["base_config_sha256"]:
        raise RuntimeError(f"Primary run uses a different config: {run_id}")
    if int(metadata.get("test_examples", -1)) <= 0:
        raise RuntimeError(f"Primary run has no recorded test example count: {run_id}")

    configured_checkpoint = (
        Path(context["base_config"]["paths"]["checkpoints"]) / f"{run_id}.pt"
    )
    configured_history = root / "history" / f"{run_id}.csv"
    recorded_checkpoint = Path(str(metadata.get("checkpoint", "")))
    recorded_history = Path(str(metadata.get("history", "")))
    if recorded_checkpoint.resolve() != configured_checkpoint.resolve():
        raise RuntimeError(f"Primary checkpoint path mismatch for {run_id}")
    if recorded_history.resolve() != configured_history.resolve():
        raise RuntimeError(f"Primary history path mismatch for {run_id}")

    predictions_path = root / "preds" / f"{run_id}.npz"
    _verify_primary_artifact_hash(
        run_id, "checkpoint", configured_checkpoint, metadata, "checkpoint_sha256"
    )
    _verify_primary_artifact_hash(
        run_id, "history", configured_history, metadata, "history_sha256"
    )
    _verify_primary_artifact_hash(
        run_id, "prediction", predictions_path, metadata, "predictions_sha256"
    )
    predictions = _load_npz(predictions_path)
    if len(predictions["y_true"]) != int(metadata["test_examples"]):
        raise RuntimeError(f"Primary prediction archive is incomplete: {run_id}")
    capacity = metadata.get("selected_model_capacity", {})
    params = int(capacity.get("trainable_parameters", -1))
    if params < 1:
        raise RuntimeError(f"Primary run has no selected model capacity: {run_id}")
    model_identity = str(capacity.get("model_name", "")).strip().lower()
    expected_identity = {
        "bilstm": model_identity == "bilstm",
        "transformer": model_identity.startswith("transformer"),
        "mamba": model_identity == "mamba",
        "hybrid": model_identity == "hybrid-full",
    }
    if model not in expected_identity or not expected_identity[model]:
        raise RuntimeError(
            f"Primary run {run_id} has model identity {capacity.get('model_name')!r}, "
            f"expected the registered {model!r} family."
        )
    if capacity.get("variant") != "full" or metadata.get("experiment_tag") not in (None, ""):
        raise RuntimeError(
            f"Primary run {run_id} is not an untagged full architecture result."
        )
    return predictions, params, sha256_file(predictions_path), run_id



def validate_primary_matrix(context: dict) -> dict:
    """Require complete Tier A primary evidence before supplemental comparisons."""
    expected_seeds = (0, 1, 2, 3, 4)
    seeds = tuple(int(value) for value in context.get("seeds", ()))
    if seeds != expected_seeds:
        raise RuntimeError(
            "Supplemental comparisons require the complete five seed primary matrix "
            f"{expected_seeds}; current seeds are {seeds}."
        )

    expected_windows = (0.8, 3.0, 6.0, 12.0)
    supplemental_windows = tuple(
        float(value) for value in context.get("windows_seconds", ())
    )
    primary_windows = tuple(
        float(value)
        for value in context["base_config"]["data"]["mitbih"]["window_seconds"]
    )
    if supplemental_windows != expected_windows or primary_windows != expected_windows:
        raise RuntimeError(
            "Supplemental comparisons require the complete Tier A primary window matrix "
            f"{expected_windows}; primary={primary_windows}, supplemental={supplemental_windows}."
        )

    reference = None
    run_ids = []
    checked_parameters = {}
    for window in expected_windows:
        for model in PRIMARY_MODELS:
            parameter_counts = []
            for run_seed in expected_seeds:
                predictions, parameters, _digest, run_id = _load_primary(
                    context, model, window, run_seed
                )
                if reference is None:
                    reference = predictions
                else:
                    verify_prediction_alignment(
                        reference,
                        predictions,
                        context=f"primary matrix {model}, {window:g}s, seed {run_seed}",
                    )
                parameter_counts.append(int(parameters))
                run_ids.append(run_id)
            if len(set(parameter_counts)) != 1:
                raise RuntimeError(
                    f"Primary {model} parameter count varies across seeds at "
                    f"{window:g}s: {parameter_counts}."
                )
            checked_parameters[f"{model}:{window:g}s"] = parameter_counts[0]

    expected_run_count = len(PRIMARY_MODELS) * len(expected_windows) * len(expected_seeds)
    if len(run_ids) != expected_run_count or len(set(run_ids)) != expected_run_count:
        raise RuntimeError(
            "Primary Tier A preflight did not validate the exact expected set of "
            f"{expected_run_count} unique runs."
        )

    parameter_counts_by_model = {}
    for model in PRIMARY_MODELS:
        counts_across_windows = {
            checked_parameters[f"{model}:{window:g}s"]
            for window in expected_windows
        }
        if len(counts_across_windows) != 1:
            raise RuntimeError(
                f"Primary {model} parameter count changes across waveform windows: "
                f"{sorted(counts_across_windows)}."
            )
        parameter_counts_by_model[model] = int(next(iter(counts_across_windows)))

    model_config = context["base_config"]["model"]
    target_spread = float(model_config.get("parameter_match_tolerance", 0.10))
    hard_limit = float(model_config.get("parameter_match_hard_limit", 0.20))
    if (
        not np.isfinite(target_spread)
        or not np.isfinite(hard_limit)
        or target_spread < 0
        or hard_limit < target_spread
    ):
        raise RuntimeError("Primary parameter matching tolerances are invalid.")
    relative_spread_by_window = {}
    within_target_by_window = {}
    for window in expected_windows:
        counts = [
            checked_parameters[f"{model}:{window:g}s"]
            for model in PRIMARY_MODELS
        ]
        mean_count = float(np.mean(counts))
        spread = float((max(counts) - min(counts)) / mean_count)
        relative_spread_by_window[f"{window:g}s"] = spread
        within_target_by_window[f"{window:g}s"] = bool(spread <= target_spread)
        if spread > hard_limit:
            raise RuntimeError(
                f"Primary model parameter spread at {window:g}s is {spread:.3%}, "
                f"above the registered hard limit {hard_limit:.3%}."
            )

    return {
        "status": "complete",
        "tier": "A",
        "primary_models": list(PRIMARY_MODELS),
        "windows_seconds": list(expected_windows),
        "seed_ids": list(expected_seeds),
        "validated_run_count": len(run_ids),
        "expected_run_count": expected_run_count,
        "parameter_counts_by_model_window": checked_parameters,
        "parameter_counts_by_model": parameter_counts_by_model,
        "parameter_relative_spread_by_window": relative_spread_by_window,
        "within_soft_parameter_target_by_window": within_target_by_window,
        "parameter_match_soft_target": target_spread,
        "parameter_match_hard_limit": hard_limit,
        "beat_identity_alignment": "all 80 primary prediction archives matched exactly",
    }

def _load_supplemental(context, model, window, seed, gate_hashes):
    run_id = _supplemental_run_id(model, window, seed, context["protocol"])
    run_dir = supplemental_root(context["base_config"]) / "runs" / run_id
    metadata = _read_metadata(run_dir / "metadata.json", context)
    context_key = "context_independent" if model == "rr_only" else format(float(window), "g")
    expected = {
        "run_id": run_id,
        "model": model,
        "context_key": context_key,
        "seed": int(seed),
        "window_seconds": float(window),
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "rr_feature_metadata_sha256": context["rr_feature_metadata_sha256"],
        "g1_approval_sha256": context["g1_approval_sha256"],
        "g2_capacity_sha256": gate_hashes["G2_capacity"],
        "g3_overfit_sha256": gate_hashes["G3_overfit"],
        "g4_approval_sha256": gate_hashes["G4_approval"],
        "g5_learning_rates_sha256": gate_hashes["G5_learning_rates"],
        "status": "complete",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"Supplemental run {run_id} has stale or invalid {key} metadata")
    predictions_path = run_dir / "predictions.npz"
    predictions = _load_npz(predictions_path)
    if len(predictions["y_true"]) != int(metadata.get("test_examples", -1)):
        raise RuntimeError(f"Supplemental predictions are incomplete: {run_id}")
    for filename, field in (
        ("checkpoint.pt", "checkpoint_sha256"),
        ("history.csv", "history_sha256"),
        ("predictions.npz", "predictions_sha256"),
    ):
        path = run_dir / filename
        if not path.is_file() or sha256_file(path) != metadata.get(field):
            raise RuntimeError(f"Supplemental artifact is missing or corrupt: {path}")
    params = int(metadata.get("model_capacity", {}).get("trainable_parameters", -1))
    if params < 1:
        raise RuntimeError(f"Supplemental run has no model capacity metadata: {run_id}")
    return predictions, params, sha256_file(predictions_path), run_id


def _compare_seeded_runs(predictions_a, predictions_b, expected_seeds, context, n_resamples, confidence, bootstrap_seed):
    if tuple(sorted(predictions_a)) != expected_seeds:
        raise ValueError(f"Model A has an incomplete training seed set for {context}")
    if tuple(sorted(predictions_b)) != expected_seeds:
        raise ValueError(f"Model B has an incomplete training seed set for {context}")
    anchor = predictions_a[expected_seeds[0]]
    for seed in expected_seeds:
        verify_prediction_alignment(anchor, predictions_a[seed], context=f"{context}, A seed {seed}")
        verify_prediction_alignment(anchor, predictions_b[seed], context=f"{context}, B seed {seed}")
    result = cluster_seed_bootstrap_paired_macro_f1(
        anchor["y_true"],
        {seed: predictions_a[seed]["y_pred"] for seed in expected_seeds},
        {seed: predictions_b[seed]["y_pred"] for seed in expected_seeds},
        anchor["subject_groups"],
        labels=tuple(range(len(AAMI_MACRO_CLASSES))),
        n_resamples=n_resamples,
        confidence=confidence,
        seed=bootstrap_seed,
    )
    result["seed_ids"] = ",".join(str(seed) for seed in expected_seeds)
    result["test_beats"] = int(anchor["y_true"].size)
    return result


def analyze_supplemental(base_config_path, supplemental_config_path, n_resamples=None, confidence=0.95, seed=20261225):
    context = load_supplemental_context(
        base_config_path, supplemental_config_path, require_g1=True, require_rr=True
    )
    primary_matrix_validation = validate_primary_matrix(context)
    seeds = tuple(context["seeds"])
    if len(seeds) != 5:
        raise RuntimeError("A16 requires all five registered training seeds.")
    gate_names = ("G2_capacity", "G3_overfit", "G4_approval", "G5_learning_rates")
    gates = {
        "G2_capacity": read_supplemental_gate(context, "G2_capacity", expected_status="PASS"),
        "G3_overfit": read_supplemental_gate(context, "G3_overfit", expected_status="PASS"),
        "G4_approval": read_supplemental_g4_approval(context),
        "G5_learning_rates": read_supplemental_gate(
            context, "G5_learning_rates", expected_status="validation_selected"
        ),
    }
    validate_supplemental_learning_rate_payload(context, gates["G5_learning_rates"])
    if gates["G5_learning_rates"].get("test_records_touched") is not False:
        raise RuntimeError("Learning rate selection touched test records.")
    gate_hashes = {
        name: sha256_file(context["supplemental_root"] / "gates" / f"{name}.json")
        for name in gate_names
    }
    n_resamples = int(
        n_resamples if n_resamples is not None
        else context["base_config"].get("evaluation", {}).get("bootstrap_resamples", 5000)
    )
    if n_resamples < 1000 or not 0.0 < confidence < 1.0:
        raise ValueError("Use at least 1,000 resamples and a valid confidence level.")

    rows = []
    prediction_hashes = {}
    parameter_counts = {}
    rr_only_cache = {}
    counter = 0

    def load_wave_model(model, window):
        bundles, params = {}, {}
        for run_seed in seeds:
            bundle, count, digest, run_id = _load_supplemental(
                context, model, window, run_seed, gate_hashes
            )
            bundles[run_seed] = bundle
            params[run_seed] = count
            prediction_hashes[run_id] = digest
        return bundles, params

    def load_rr_only():
        if rr_only_cache:
            return rr_only_cache["predictions"], rr_only_cache["params"]
        bundles, params = {}, {}
        reference_window = context["context_independent_reference_window_seconds"]
        for run_seed in seeds:
            bundle, count, digest, run_id = _load_supplemental(
                context, "rr_only", reference_window, run_seed, gate_hashes
            )
            bundles[run_seed] = bundle
            params[run_seed] = count
            prediction_hashes[run_id] = digest
        rr_only_cache["predictions"] = bundles
        rr_only_cache["params"] = params
        return bundles, params

    def append_pair(window, model_a, model_b, pred_a, params_a, pred_b, params_b, label, rr_reused=False):
        nonlocal counter
        if len(set(params_a.values())) != 1 or len(set(params_b.values())) != 1:
            raise RuntimeError(f"Parameter counts differ across seeds for {label}")
        count_a = int(next(iter(params_a.values())))
        count_b = int(next(iter(params_b.values())))
        result = _compare_seeded_runs(
            pred_a, pred_b, seeds, label,
            n_resamples, confidence, seed + counter,
        )
        counter += 1
        rows.append({
            "window_s": float(window),
            "comparison": label,
            "model_a": model_a,
            "model_b": model_b,
            "params_a": count_a,
            "params_b": count_b,
            "parameter_ratio_b_to_a": float(count_b / count_a),
            "estimate_a_macro_f1": result["estimate_a"],
            "estimate_b_macro_f1": result["estimate_b"],
            "difference_a_minus_b": result["difference"],
            "ci_low": result["ci_low"],
            "ci_high": result["ci_high"],
            "confidence": result["confidence"],
            "interval_type": result["interval_type"],
            "seed_ids": result["seed_ids"],
            "n_seeds": result["n_seeds"],
            "n_patients": result["n_groups"],
            "n_test_beats": result["test_beats"],
            "class_subject_support": json.dumps(result["class_subject_support"], sort_keys=True),
            "bootstrap_absent_class_fraction": json.dumps(result["bootstrap_absent_class_fraction"], sort_keys=True),
            "n_resamples": result["n_resamples"],
            "inference_status": "exploratory_only",
            "rr_only_archive_reused_across_contexts": bool(rr_reused),
        })

    rr_only, rr_params = load_rr_only()
    for window in context["windows_seconds"]:
        cnn, cnn_params = load_wave_model("multiscale_cnn", window)
        cnn_rr, cnn_rr_params = load_wave_model("multiscale_cnn_rr", window)
        for primary in PRIMARY_MODELS:
            primary_predictions, primary_params = {}, {}
            results_root = Path(context["base_config"]["paths"]["results"])
            for run_seed in seeds:
                bundle, count, digest, run_id = _load_primary(
                    context, primary, window, run_seed
                )
                primary_predictions[run_seed] = bundle
                primary_params[run_seed] = count
                prediction_hashes[run_id] = digest
            append_pair(
                window, primary, "multiscale_cnn",
                primary_predictions, primary_params, cnn, cnn_params,
                f"{primary}_vs_multiscale_cnn",
            )
        append_pair(
            window, "multiscale_cnn_rr", "multiscale_cnn",
            cnn_rr, cnn_rr_params, cnn, cnn_params,
            "multiscale_cnn_rr_vs_multiscale_cnn",
        )
        append_pair(
            window, "rr_only", "multiscale_cnn",
            rr_only, rr_params, cnn, cnn_params,
            "rr_only_vs_multiscale_cnn",
            rr_reused=True,
        )
        append_pair(
            window, "rr_only", "multiscale_cnn_rr",
            rr_only, rr_params, cnn_rr, cnn_rr_params,
            "rr_only_vs_multiscale_cnn_rr",
            rr_reused=True,
        )

    frame = pd.DataFrame(rows)
    summary = {
        "status": "exploratory_supplemental_results",
        "git_commit": context["git_commit"],
        "created_at_utc": utc_timestamp(),
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "rr_feature_metadata_sha256": context["rr_feature_metadata_sha256"],
        "protocol": context["protocol"],
        "models": list(context["models"]),
        "contexts_by_model": {
            name: list(__import__("ecgstudy.supplemental", fromlist=["supplemental_context_keys"]).supplemental_context_keys(context, name))
            for name in context["models"]
        },
        "windows_seconds": list(context["windows_seconds"]),
        "seed_ids": list(seeds),
        "primary_matrix_validation": primary_matrix_validation,
        "n_resamples": n_resamples,
        "confidence": confidence,
        "comparison_count": len(frame),
        "unique_fitted_conditions": 9,
        "final_unique_run_count": 45,
        "rr_only_fit_count": 5,
        "rr_only_archives_reused_across_contexts": True,
        "comparisons_are_confirmatory": False,
        "parameter_matching_claim": False,
        "parameter_matching_note": "Supplemental controls are not parameter matched to the primary sequence families; parameter counts are recorded for every comparison.",
        "rr_interpretation": "Future annotation timing is an offline, annotation assisted oracle and not a deployable causal real time feature.",
        "multiplicity_note": "Supplemental contrasts are exploratory and do not replace the study wide multiplicity plan.",
        "gate_sha256": gate_hashes,
        "prediction_sha256": prediction_hashes,
    }
    return frame, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument(
        "--validate-primary-only",
        action="store_true",
        help="Validate the complete primary Tier A prediction matrix and exit.",
    )
    args = parser.parse_args()
    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    if args.validate_primary_only:
        print(json.dumps(validate_primary_matrix(context), indent=2))
        return
    root = supplemental_root(context["base_config"])
    root.mkdir(parents=True, exist_ok=True)
    frame, summary = analyze_supplemental(
        args.config, args.supplemental_config,
        n_resamples=args.resamples, confidence=args.confidence, seed=args.seed,
    )
    table = root / "comparisons.csv"
    temporary = table.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(table)
    summary["comparison_table"] = str(table)
    summary["comparison_table_sha256"] = sha256_file(table)
    write_json_atomic(root / "analysis_summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "unique_fitted_conditions": summary["unique_fitted_conditions"],
        "final_unique_run_count": summary["final_unique_run_count"],
        "comparison_count": summary["comparison_count"],
        "confirmatory": False,
        "table": str(table),
    }, indent=2))


if __name__ == "__main__":
    main()
