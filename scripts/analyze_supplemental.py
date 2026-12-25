"""Analyze supplemental controls with exact beat alignment and crossed patient and seed intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.stats import cluster_seed_bootstrap_paired_macro_f1, verify_prediction_alignment
from ecgstudy.supplemental import SUPPLEMENTAL_TIER_WINDOWS
from ecgstudy.utils import get_git_commit, load_yaml, sha256_file, utc_timestamp, write_json_atomic


PRIMARY_MODEL_NAMES = ("bilstm", "transformer", "mamba", "hybrid")


def _primary_run_id(model_name: str, window: float, seed: int, protocol: str) -> str:
    return f"mitbih_{model_name}_{window:g}s_seed{int(seed)}_{protocol}_full"


def _supplemental_run_id(model_name: str, window: float, seed: int, protocol: str) -> str:
    return f"supp_mitbih_{model_name}_{window:g}s_seed{int(seed)}_{protocol}"


def _load_npz(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction archive is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"y_true", "y_pred", "records", "samples", "subject_groups"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(
                f"Prediction archive {path} is missing fields: {sorted(missing)}."
            )
        output = {
            key: np.asarray(archive[key])
            for key in required
        }
    return output


def _load_metadata(path: Path, expected_commit: str, expected_protocol: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Run metadata is missing: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("git_commit") != expected_commit:
        raise RuntimeError(
            f"Run metadata {path} belongs to a different source revision."
        )
    if metadata.get("protocol") != expected_protocol:
        raise RuntimeError(
            f"Run metadata {path} belongs to protocol {metadata.get('protocol')!r}, "
            f"expected {expected_protocol!r}."
        )
    classes = tuple(
        metadata.get("primary_classes")
        or metadata.get("config", {}).get("data", {}).get("mitbih", {}).get("primary_classes", ())
    )
    if classes != AAMI_MACRO_CLASSES:
        raise RuntimeError(
            f"Run metadata {path} does not describe the registered N, S, V, F task."
        )
    return metadata


def _load_primary_run(
    results_root: Path,
    model_name: str,
    window: float,
    seed: int,
    protocol: str,
    expected_commit: str,
    expected_config_sha256: str,
) -> tuple[dict, str]:
    run_id = _primary_run_id(model_name, window, seed, protocol)
    metadata_path = results_root / "metadata" / f"{run_id}.json"
    metadata = _load_metadata(metadata_path, expected_commit, protocol)
    if metadata.get("run_id") != run_id:
        raise RuntimeError(f"Primary run metadata identity does not match {run_id}.")
    if metadata.get("base_config_sha256") != expected_config_sha256:
        raise RuntimeError(f"Primary run {run_id} uses a different base configuration.")
    predictions_path = results_root / "preds" / f"{run_id}.npz"
    predictions = _load_npz(predictions_path)
    if int(metadata.get("test_examples", -1)) != predictions["y_true"].size:
        raise RuntimeError(f"Primary run {run_id} prediction archive is incomplete.")
    capacity = metadata.get("selected_model_capacity", {})
    parameters = int(capacity.get("trainable_parameters", -1))
    if parameters < 1:
        raise RuntimeError(f"Primary run {run_id} lacks its selected model parameter count.")
    return predictions, sha256_file(predictions_path), parameters


def _load_supplemental_run(
    results_root: Path,
    model_name: str,
    window: float,
    seed: int,
    protocol: str,
    expected_commit: str,
    expected_config_sha256: str,
    expected_rr_sha256: str,
    expected_g5_sha256: str,
    expected_learning_rates_sha256: str,
    expected_g1_sha256: str,
) -> tuple[dict, str]:
    run_id = _supplemental_run_id(model_name, window, seed, protocol)
    run_directory = results_root / "supplemental" / "runs" / run_id
    metadata_path = run_directory / "metadata.json"
    metadata = _load_metadata(metadata_path, expected_commit, protocol)
    if metadata.get("run_id") != run_id:
        raise RuntimeError(f"Supplemental run metadata identity does not match {run_id}.")
    if metadata.get("model") != model_name:
        raise RuntimeError(f"Supplemental run {run_id} has the wrong model name.")
    if int(metadata.get("seed", -1)) != int(seed):
        raise RuntimeError(f"Supplemental run {run_id} has the wrong training seed.")
    if not np.isclose(float(metadata.get("window_seconds", -1)), float(window)):
        raise RuntimeError(f"Supplemental run {run_id} has the wrong reference window.")
    if metadata.get("config_sha256") != expected_config_sha256:
        raise RuntimeError(f"Supplemental run {run_id} uses a different base configuration.")
    if metadata.get("rr_feature_metadata_sha256") != expected_rr_sha256:
        raise RuntimeError(f"Supplemental run {run_id} uses different RR feature artifacts.")
    if metadata.get("g5_report_sha256") != expected_g5_sha256:
        raise RuntimeError(f"Supplemental run {run_id} uses stale G5 approval evidence.")
    if metadata.get("learning_rates_sha256") != expected_learning_rates_sha256:
        raise RuntimeError(f"Supplemental run {run_id} uses stale supplemental learning rates.")
    if metadata.get("g1_approval_sha256") != expected_g1_sha256:
        raise RuntimeError(f"Supplemental run {run_id} uses a different G1 data approval.")
    if metadata.get("status") != "complete":
        raise RuntimeError(f"Supplemental run {run_id} is not marked complete.")
    predictions_path = run_directory / "predictions.npz"
    predictions = _load_npz(predictions_path)
    if int(metadata.get("test_examples", -1)) != predictions["y_true"].size:
        raise RuntimeError(f"Supplemental run {run_id} prediction archive is incomplete.")
    if sha256_file(run_directory / "checkpoint.pt") != metadata.get("checkpoint_sha256"):
        raise RuntimeError(f"Supplemental checkpoint for {run_id} is corrupt or stale.")
    if sha256_file(predictions_path) != metadata.get("predictions_sha256"):
        raise RuntimeError(f"Supplemental predictions for {run_id} are corrupt or stale.")
    parameters = int(metadata.get("model_capacity", {}).get("trainable_parameters", -1))
    if parameters < 1:
        raise RuntimeError(f"Supplemental run {run_id} lacks its trainable parameter count.")
    return predictions, sha256_file(predictions_path), parameters


def _compare_seeded_runs(
    predictions_a: dict[int, dict],
    predictions_b: dict[int, dict],
    expected_seeds: tuple[int, ...],
    context: str,
    n_resamples: int,
    confidence: float,
    bootstrap_seed: int,
) -> dict:
    if tuple(sorted(predictions_a)) != expected_seeds:
        raise ValueError(
            f"Model A has an incomplete training seed set for {context}: "
            f"{sorted(predictions_a)}, expected {list(expected_seeds)}."
        )
    if tuple(sorted(predictions_b)) != expected_seeds:
        raise ValueError(
            f"Model B has an incomplete training seed set for {context}: "
            f"{sorted(predictions_b)}, expected {list(expected_seeds)}."
        )
    anchor = predictions_a[expected_seeds[0]]
    for seed in expected_seeds:
        verify_prediction_alignment(
            anchor,
            predictions_a[seed],
            context=f"{context}, model A, seed {seed}",
        )
        verify_prediction_alignment(
            anchor,
            predictions_b[seed],
            context=f"{context}, model B, seed {seed}",
        )
        if not np.array_equal(
            predictions_a[seed]["y_true"], predictions_b[seed]["y_true"]
        ):
            raise ValueError(
                f"True labels differ between model A and model B at seed {seed}: {context}"
            )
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
    result["test_patients"] = int(np.unique(anchor["subject_groups"]).size)
    return result


def build_supplemental_comparisons(
    config_path: str | Path,
    tier: str,
    n_resamples: int | None = None,
    confidence: float = 0.95,
    seed: int = 20261225,
) -> tuple[pd.DataFrame, dict]:
    config_path = Path(config_path)
    config = load_yaml(config_path)
    protocol = str(config.get("protocol", "strict_subject"))
    if protocol != "strict_subject":
        raise ValueError("The primary supplemental analysis requires strict_subject.")
    expected_commit = get_git_commit()
    config_hash = sha256_file(config_path)
    results_root = Path(config["paths"]["results"])
    rr_metadata_path = (
        Path(config["paths"]["processed_data"])
        / "rr_features"
        / f"rr_feature_metadata_{protocol}.json"
    )
    if not rr_metadata_path.is_file():
        raise FileNotFoundError("RR feature metadata is missing. Prepare RR features first.")
    rr_metadata = json.loads(rr_metadata_path.read_text(encoding="utf-8"))
    if rr_metadata.get("git_commit") != expected_commit:
        raise RuntimeError("RR feature metadata belongs to a different source revision.")
    if rr_metadata.get("config_sha256") != config_hash:
        raise RuntimeError("RR feature metadata belongs to a different configuration.")
    rr_hash = sha256_file(rr_metadata_path)
    index_path = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    from ecgstudy.experiment import validate_g1_data_approval
    from ecgstudy.supplemental import (
        load_supplemental_gates,
        load_supplemental_learning_rates,
        validate_rr_feature_artifacts,
    )
    validate_g1_data_approval(config_path, config, index_path)
    rr_artifacts = validate_rr_feature_artifacts(config_path, config, index_path)
    g5, _g5_path, g5_hash = load_supplemental_gates(
        config_path, config, rr_artifacts, require_approved=True
    )
    tier = str(tier)
    if g5.get("approved_tier") != tier:
        raise RuntimeError("Requested analysis tier differs from approved G5 supplemental tier.")
    _learning_rate_data, learning_rate_hash = load_supplemental_learning_rates(
        Path("configs/supplemental_learning_rates.json"),
        config_path,
        rr_artifacts,
    )
    g1_path = Path(config["paths"]["results"]) / "gates" / "G1_data_approval.json"
    g1_hash = sha256_file(g1_path)
    if tier not in SUPPLEMENTAL_TIER_WINDOWS:
        raise ValueError(f"Unknown supplemental tier {tier!r}.")
    windows = tuple(SUPPLEMENTAL_TIER_WINDOWS[tier])
    seeds = tuple(range(5 if tier == "A" else 3))
    resamples = int(
        n_resamples
        if n_resamples is not None
        else config.get("evaluation", {}).get("bootstrap_resamples", 2000)
    )
    if resamples < 1000:
        raise ValueError("Supplemental crossed bootstrap needs at least 1,000 resamples.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between zero and one.")

    rows = []
    prediction_hashes: dict[str, str] = {}

    parameter_counts: dict[str, dict[int, int]] = {}

    def load_primary(model, window):
        values = {}
        parameter_counts[f"primary:{model}:{window:g}s"] = {}
        for run_seed in seeds:
            result, digest, parameter_count = _load_primary_run(
                results_root, model, window, run_seed, protocol,
                expected_commit, config_hash,
            )
            values[run_seed] = result
            parameter_counts[f"primary:{model}:{window:g}s"][run_seed] = parameter_count
            prediction_hashes[_primary_run_id(model, window, run_seed, protocol)] = digest
        return values

    def load_supplemental(model, window):
        values = {}
        parameter_counts[f"supplemental:{model}:{window:g}s"] = {}
        for run_seed in seeds:
            result, digest, parameter_count = _load_supplemental_run(
                results_root, model, window, run_seed, protocol,
                expected_commit, config_hash, rr_hash,
                g5_hash, learning_rate_hash, g1_hash,
            )
            values[run_seed] = result
            parameter_counts[f"supplemental:{model}:{window:g}s"][run_seed] = parameter_count
            prediction_hashes[_supplemental_run_id(model, window, run_seed, protocol)] = digest
        return values

    def append_pair(
        window,
        comparison_name,
        model_a_name,
        model_b_name,
        predictions_a,
        predictions_b,
        parameters_a,
        parameters_b,
        comparison_seed,
    ):
        parameter_values_a = set(parameters_a.values())
        parameter_values_b = set(parameters_b.values())
        if len(parameter_values_a) != 1 or len(parameter_values_b) != 1:
            raise RuntimeError(
                f"Model parameter counts change across seeds for {comparison_name} at {window:g}s."
            )
        parameter_count_a = int(next(iter(parameter_values_a)))
        parameter_count_b = int(next(iter(parameter_values_b)))
        result = _compare_seeded_runs(
            predictions_a,
            predictions_b,
            seeds,
            context=f"{comparison_name} at {window:g}s",
            n_resamples=resamples,
            confidence=confidence,
            bootstrap_seed=comparison_seed,
        )
        rows.append({
            "tier": tier,
            "protocol": protocol,
            "window_s": float(window),
            "comparison": comparison_name,
            "model_a": model_a_name,
            "model_b": model_b_name,
            "params_a": parameter_count_a,
            "params_b": parameter_count_b,
            "parameter_ratio_b_to_a": float(parameter_count_b / parameter_count_a),
            "estimate_a": result["estimate_a"],
            "estimate_b": result["estimate_b"],
            "difference_a_minus_b": result["difference"],
            "ci_low": result["ci_low"],
            "ci_high": result["ci_high"],
            "confidence": result["confidence"],
            "interval_type": result["interval_type"],
            "seed_ids": result["seed_ids"],
            "n_seeds": result["n_seeds"],
            "n_patients": result["n_groups"],
            "n_test_beats": result["test_beats"],
            "class_subject_support": json.dumps({
                AAMI_MACRO_CLASSES[int(key)]: value
                for key, value in result["class_subject_support"].items()
            }, sort_keys=True),
            "bootstrap_absent_class_fraction": json.dumps({
                AAMI_MACRO_CLASSES[int(key)]: value
                for key, value in result["bootstrap_absent_class_fraction"].items()
            }, sort_keys=True),
            "n_resamples": result["n_resamples"],
            "inference_status": "exploratory_only",
            "test_prediction_identity": "exactly aligned by record, sample, subject, and target",
        })

    counter = 0
    for window in windows:
        cnn = load_supplemental("multiscale_cnn", window)
        cnn_rr = load_supplemental("multiscale_cnn_rr", window)
        for primary_model in PRIMARY_MODEL_NAMES:
            primary = load_primary(primary_model, window)
            append_pair(
                window,
                "primary_vs_multiscale_cnn",
                primary_model,
                "multiscale_cnn",
                primary,
                cnn,
                parameter_counts[f"primary:{primary_model}:{window:g}s"],
                parameter_counts[f"supplemental:multiscale_cnn:{window:g}s"],
                seed + counter,
            )
            counter += 1
        append_pair(
            window,
            "multiscale_cnn_rr_vs_multiscale_cnn",
            "multiscale_cnn_rr",
            "multiscale_cnn",
            cnn_rr,
            cnn,
            parameter_counts[f"supplemental:multiscale_cnn_rr:{window:g}s"],
            parameter_counts[f"supplemental:multiscale_cnn:{window:g}s"],
            seed + counter,
        )
        counter += 1

    rr_only = load_supplemental("rr_only", 3.0)
    cnn_3s = load_supplemental("multiscale_cnn", 3.0)
    cnn_rr_3s = load_supplemental("multiscale_cnn_rr", 3.0)
    append_pair(
        3.0,
        "rr_only_vs_multiscale_cnn",
        "rr_only",
        "multiscale_cnn",
        rr_only,
        cnn_3s,
        parameter_counts["supplemental:rr_only:3s"],
        parameter_counts["supplemental:multiscale_cnn:3s"],
        seed + counter,
    )
    counter += 1
    append_pair(
        3.0,
        "rr_only_vs_multiscale_cnn_rr",
        "rr_only",
        "multiscale_cnn_rr",
        rr_only,
        cnn_rr_3s,
        parameter_counts["supplemental:rr_only:3s"],
        parameter_counts["supplemental:multiscale_cnn_rr:3s"],
        seed + counter,
    )

    frame = pd.DataFrame(rows)
    summary = {
        "status": "exploratory_supplemental_results",
        "created_at_utc": utc_timestamp(),
        "git_commit": expected_commit,
        "config_sha256": config_hash,
        "rr_feature_metadata_sha256": rr_hash,
        "protocol": protocol,
        "tier": tier,
        "windows_seconds": list(windows),
        "seed_ids": list(seeds),
        "n_resamples": resamples,
        "confidence": confidence,
        "comparison_count": int(len(frame)),
        "comparisons_are_confirmatory": False,
        "multiplicity_note": (
            "These supplemental pairwise intervals are exploratory. They are not used to "
            "claim confirmatory superiority or non inferiority. The study wide multiplicity "
            "plan remains separate."
        ),
        "rr_feature_interpretation": (
            "RR inputs use future annotation timing and are oracle, offline, and annotation assisted. "
            "They are not deployable real time features."
        ),
        "prediction_sha256": prediction_hashes,
        "parameter_counts_by_run_family": {
            key: {str(seed_id): value for seed_id, value in mapping.items()}
            for key, mapping in parameter_counts.items()
        },
        "parameter_matching_note": (
            "The supplemental controls are not parameter matched to the primary models. "
            "Parameter counts are reported for every comparison and should be considered "
            "when interpreting performance differences."
        ),
    }
    return frame, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--tier", choices=sorted(SUPPLEMENTAL_TIER_WINDOWS), required=True)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    results_root = Path(load_yaml(args.config)["paths"]["results"])
    output_root = results_root / "supplemental"
    output_root.mkdir(parents=True, exist_ok=True)
    frame, summary = build_supplemental_comparisons(
        args.config,
        args.tier,
        n_resamples=args.resamples,
        confidence=args.confidence,
        seed=args.seed,
    )
    table_path = output_root / "comparisons.csv"
    temporary = table_path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(table_path)
    summary["comparison_table"] = str(table_path)
    summary["comparison_table_sha256"] = sha256_file(table_path)
    summary_path = output_root / "analysis_summary.json"
    write_json_atomic(summary_path, summary)
    print(json.dumps({
        "status": summary["status"],
        "comparison_count": summary["comparison_count"],
        "table": str(table_path),
        "summary": str(summary_path),
        "confirmatory": False,
    }, indent=2))


if __name__ == "__main__":
    main()
