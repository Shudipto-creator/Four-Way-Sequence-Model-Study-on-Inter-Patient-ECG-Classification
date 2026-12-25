"""Patient clustered model comparisons and sequence scaling analysis."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.stats import (
    cluster_bootstrap_paired_macro_f1,
    cluster_bootstrap_seed_averaged_metric,
    cluster_bootstrap_seed_averaged_paired_macro_f1,
    cluster_seed_bootstrap_paired_macro_f1,
    fit_loglog_slope,
    verify_prediction_alignment,
)
from ecgstudy.utils import (
    get_git_commit, load_yaml, sha256_file, utc_timestamp, validate_artifact_revision,
)


def load_prediction(path: Path, expected_count: int | None = None):
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file for completed run: {path}")
    required = {"y_true", "y_pred", "subject_groups", "records", "samples"}
    with np.load(path, allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing prediction arrays: {sorted(missing)}")
        raw = {key: np.asarray(archive[key]) for key in required}

    target = raw["y_true"]
    if target.ndim != 1:
        raise ValueError(f"{path} y_true must be one dimensional.")
    expected_shape = target.shape
    for field in ("y_pred", "subject_groups", "records", "samples"):
        if raw[field].ndim != 1 or raw[field].shape != expected_shape:
            raise ValueError(
                f"{path} prediction field {field!r} is not aligned with y_true."
            )
    for field in ("y_true", "y_pred", "records", "samples"):
        if raw[field].dtype.kind not in "iu":
            raise ValueError(f"{path} {field} must use an integer data type.")
    if raw["subject_groups"].dtype.kind not in "US":
        raise ValueError(f"{path} subject_groups must use a string data type.")
    if expected_count is not None:
        if (
            isinstance(expected_count, bool)
            or not isinstance(expected_count, int)
            or expected_count < 1
        ):
            raise ValueError("Expected test example count must be a positive integer.")
        if target.size != expected_count:
            raise RuntimeError(
                f"{path} contains {target.size} beat rows, expected {expected_count}."
            )
    if (
        np.any(raw["y_true"] < 0)
        or np.any(raw["y_true"] >= 4)
        or np.any(raw["y_pred"] < 0)
        or np.any(raw["y_pred"] >= 4)
    ):
        raise ValueError(f"{path} contains class IDs outside the registered four class task.")

    bundle = {
        "y_true": raw["y_true"].astype(np.int64, copy=False),
        "y_pred": raw["y_pred"].astype(np.int64, copy=False),
        "subject_groups": raw["subject_groups"].astype(str, copy=False),
        "records": raw["records"].astype(np.int64, copy=False),
        "samples": raw["samples"].astype(np.int64, copy=False),
    }
    verify_prediction_alignment(bundle, bundle, context=path.name)
    return bundle


def load_prediction_for_run(results_root: Path, row: pd.Series) -> dict:
    """Load a primary prediction archive only when run metadata and its hash agree."""
    run_id = str(row["run_id"])
    metadata_path = results_root / "metadata" / f"{run_id}.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing run metadata for completed run {run_id}: {metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid run metadata for {run_id}: {exc}") from exc

    expected_identity = {
        "run_id": run_id,
        "git_commit": str(row["git_commit"]),
        "config_sha256": str(row["config_sha256"]),
        "protocol": str(row["protocol"]),
    }
    for field, expected in expected_identity.items():
        if metadata.get(field) != expected:
            raise RuntimeError(
                f"Primary run metadata {field} mismatch for {run_id}."
            )

    expected_count = metadata.get("test_examples")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count < 1
    ):
        raise RuntimeError(
            f"Primary run metadata has an invalid expected test example count for {run_id}."
        )

    prediction_path = results_root / "preds" / f"{run_id}.npz"
    expected_hash = metadata.get("predictions_sha256")
    if not isinstance(expected_hash, str) or sha256_file(prediction_path) != expected_hash:
        raise RuntimeError(
            f"Primary prediction archive hash mismatch or missing hash for {run_id}."
        )
    return load_prediction(prediction_path, expected_count=expected_count)


def verify_aligned(reference: dict, candidate: dict, context: str):
    verify_prediction_alignment(reference, candidate, context)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    config = load_yaml(args.config)
    evaluation = config["evaluation"]
    confirmatory_resamples = int(evaluation["confirmatory_bootstrap_resamples"])
    confirmatory_confidence = float(evaluation["confirmatory_confidence_level"])
    expected_confidence = 1.0 - (
        float(evaluation["confirmatory_familywise_alpha"])
        / len(evaluation["confirmatory_hypothesis_families"])
    )
    if not np.isclose(confirmatory_confidence, expected_confidence, rtol=0.0, atol=1e-12):
        raise ValueError("Confirmatory confidence level does not match the registered familywise alpha.")
    if args.resamples is not None and args.resamples < confirmatory_resamples:
        raise ValueError(
            f"Confirmatory analysis requires at least {confirmatory_resamples} bootstrap resamples."
        )
    resamples = max(
        confirmatory_resamples,
        int(args.resamples) if args.resamples is not None else confirmatory_resamples,
    )

    root = Path(args.results)
    run_path = root / "runs.csv"
    if not run_path.is_file():
        print("No run ledger found. Statistical comparisons were not generated.")
        return
    runs = pd.read_csv(run_path)
    required = {"run_id", "dataset", "protocol", "model", "variant", "window_s", "seed"}
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"runs.csv is missing columns: {sorted(missing)}")
    mitbih = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"] == "full")
    ].copy()
    validate_artifact_revision(mitbih, "full MIT-BIH run ledger")
    if not mitbih.empty:
        config_hashes = set(mitbih["config_sha256"].dropna().astype(str))
        if len(config_hashes) != 1:
            raise RuntimeError(
                f"Full MIT-BIH results mix configuration hashes: {sorted(config_hashes)}."
            )
    if mitbih.empty:
        print("No full MIT-BIH runs found. Statistical comparisons were not generated.")
        return

    prediction_root = root / "preds"
    cache = {}
    per_seed_rows = []
    group_fields = ["protocol", "window_s", "seed"]
    for group_key, group in mitbih.groupby(group_fields, dropna=False):
        by_model = {}
        for _, row in group.iterrows():
            model_name = str(row["model"])
            prediction = load_prediction_for_run(root, row)
            if model_name in by_model:
                raise ValueError(f"Duplicate full model rows for {group_key}, {model_name}")
            by_model[model_name] = prediction
            cache[(group_key[0], float(group_key[1]), int(group_key[2]), model_name)] = prediction
        for (model_a, output_a), (model_b, output_b) in itertools.combinations(
            sorted(by_model.items()), 2
        ):
            verify_aligned(output_a, output_b, f"{group_key}: {model_a} vs {model_b}")
            result = cluster_bootstrap_paired_macro_f1(
                output_a["y_true"], output_a["y_pred"], output_b["y_pred"],
                output_a["subject_groups"], labels=(0, 1, 2, 3),
                n_resamples=resamples, confidence=confirmatory_confidence,
                seed=args.seed + int(group_key[2]) + sum(ord(c) for c in model_a + model_b),
            )
            per_seed_rows.append({
                "protocol": group_key[0], "window_s": group_key[1], "seed": group_key[2],
                "model_a": model_a, "model_b": model_b, **result,
                "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
            })

    output = root / "statistics"
    output.mkdir(parents=True, exist_ok=True)
    if per_seed_rows:
        per_seed = pd.DataFrame(per_seed_rows)
        per_seed.to_csv(output / "paired_patient_bootstrap_per_seed.csv", index=False)
        (output / "paired_patient_bootstrap_per_seed.md").write_text(
            per_seed.to_markdown(index=False), encoding="utf-8"
        )

    seed_averaged_rows = []
    for (protocol, window), group in mitbih.groupby(["protocol", "window_s"], dropna=False):
        models = sorted(group["model"].astype(str).unique())
        for model_a, model_b in itertools.combinations(models, 2):
            seeds_a = {
                int(seed) for seed in group.loc[group["model"] == model_a, "seed"].tolist()
            }
            seeds_b = {
                int(seed) for seed in group.loc[group["model"] == model_b, "seed"].tolist()
            }
            matched_seeds = sorted(seeds_a & seeds_b)
            if not matched_seeds:
                continue
            anchor = cache[(protocol, float(window), matched_seeds[0], model_a)]
            predictions_a, predictions_b = {}, {}
            for run_seed in matched_seeds:
                output_a = cache[(protocol, float(window), run_seed, model_a)]
                output_b = cache[(protocol, float(window), run_seed, model_b)]
                verify_aligned(anchor, output_a, f"{protocol}, {window}s, {model_a}, seed {run_seed}")
                verify_aligned(anchor, output_b, f"{protocol}, {window}s, {model_b}, seed {run_seed}")
                predictions_a[run_seed] = output_a["y_pred"]
                predictions_b[run_seed] = output_b["y_pred"]
            result = cluster_bootstrap_seed_averaged_paired_macro_f1(
                anchor["y_true"], predictions_a, predictions_b, anchor["subject_groups"],
                labels=(0, 1, 2, 3), n_resamples=resamples, confidence=confirmatory_confidence,
                seed=args.seed + sum(ord(c) for c in model_a + model_b) + int(round(float(window) * 100)),
            )
            seed_averaged_rows.append({
                "protocol": protocol, "window_s": window,
                "model_a": model_a, "model_b": model_b,
                "seed_ids": ",".join(str(value) for value in matched_seeds),
                **result, "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
            })
    crossed_rows = []
    for (protocol, window), group in mitbih.groupby(["protocol", "window_s"], dropna=False):
        models = sorted(group["model"].astype(str).unique())
        for model_a, model_b in itertools.combinations(models, 2):
            seeds_a = {int(value) for value in group.loc[group["model"] == model_a, "seed"]}
            seeds_b = {int(value) for value in group.loc[group["model"] == model_b, "seed"]}
            matched_seeds = sorted(seeds_a & seeds_b)
            if len(matched_seeds) < 2:
                continue
            anchor = cache[(protocol, float(window), matched_seeds[0], model_a)]
            predictions_a, predictions_b = {}, {}
            for run_seed in matched_seeds:
                output_a = cache[(protocol, float(window), run_seed, model_a)]
                output_b = cache[(protocol, float(window), run_seed, model_b)]
                verify_aligned(anchor, output_a, f"{protocol}, {window}s, {model_a}, seed {run_seed}")
                verify_aligned(anchor, output_b, f"{protocol}, {window}s, {model_b}, seed {run_seed}")
                predictions_a[run_seed] = output_a["y_pred"]
                predictions_b[run_seed] = output_b["y_pred"]
            result = cluster_seed_bootstrap_paired_macro_f1(
                anchor["y_true"], predictions_a, predictions_b, anchor["subject_groups"],
                labels=(0, 1, 2, 3), n_resamples=resamples, confidence=confirmatory_confidence,
                seed=args.seed + sum(ord(c) for c in model_a + model_b)
                + int(round(float(window) * 100)) + 700_001,
            )
            crossed_rows.append({
                "protocol": protocol, "window_s": window,
                "model_a": model_a, "model_b": model_b,
                "variant_a": "full", "variant_b": "full",
                "seed_ids": ",".join(str(value) for value in matched_seeds),
                **result, "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
            })
    if crossed_rows:
        crossed_frame = pd.DataFrame(crossed_rows)
        crossed_frame.to_csv(output / "paired_crossed_patient_seed_bootstrap.csv", index=False)
        (output / "paired_crossed_patient_seed_bootstrap.md").write_text(
            crossed_frame.to_markdown(index=False), encoding="utf-8"
        )

    if seed_averaged_rows:
        averaged = pd.DataFrame(seed_averaged_rows)
        averaged.to_csv(output / "paired_patient_bootstrap_seed_averaged.csv", index=False)
        (output / "paired_patient_bootstrap_seed_averaged.md").write_text(
            averaged.to_markdown(index=False), encoding="utf-8"
        )
        print(
            f"Saved {len(averaged)} seed averaged paired patient bootstrap comparisons. "
            "Each resample uses the same patient clusters for both models and all matched seeds."
        )
    else:
        print("No matched multi-seed model pairs were available for seed averaged inference.")

    single_model_rows = []
    for (protocol, window, model_name), group in mitbih.groupby(
        ["protocol", "window_s", "model"], dropna=False
    ):
        matched_seeds = sorted({int(value) for value in group["seed"].tolist()})
        if not matched_seeds:
            continue
        anchor = cache[(protocol, float(window), matched_seeds[0], model_name)]
        predictions = {}
        for run_seed in matched_seeds:
            current = cache[(protocol, float(window), run_seed, model_name)]
            verify_aligned(anchor, current, f"{protocol}, {window}s, {model_name}, seed {run_seed}")
            predictions[run_seed] = current["y_pred"]
        result = cluster_bootstrap_seed_averaged_metric(
            anchor["y_true"], predictions, anchor["subject_groups"],
            labels=(0, 1, 2, 3), n_resamples=resamples, confidence=confirmatory_confidence,
            seed=args.seed + sum(ord(char) for char in model_name)
            + int(round(float(window) * 100)),
        )
        result.pop("seed_scores", None)
        single_model_rows.append({
            "protocol": protocol,
            "window_s": window,
            "model": model_name,
            "seed_ids": ",".join(str(value) for value in matched_seeds),
            **result,
            "timestamp": utc_timestamp(),
            "git_commit": get_git_commit(),
        })
    if single_model_rows:
        single_frame = pd.DataFrame(single_model_rows)
        single_frame.to_csv(output / "macro_f1_seed_averaged_ci.csv", index=False)
        (output / "macro_f1_seed_averaged_ci.md").write_text(
            single_frame.to_markdown(index=False), encoding="utf-8"
        )

    # H1 context gain: compare identical held-out beats and patients across durations.
    context_rows = []
    class_rows = []
    windows = sorted({float(value) for value in mitbih["window_s"].dropna().tolist()})
    window_pairs = [
        (short, long)
        for short, long in ((0.8, 3.0), (0.8, 12.0))
        if short in windows and long in windows
    ]
    for (protocol, model_name), group in mitbih.groupby(
        ["protocol", "model"], dropna=False
    ):
        for short_window, long_window in window_pairs:
            short_group = group.loc[group["window_s"] == short_window]
            long_group = group.loc[group["window_s"] == long_window]
            matched_seeds = sorted(
                {int(value) for value in short_group["seed"].tolist()}
                & {int(value) for value in long_group["seed"].tolist()}
            )
            if not matched_seeds:
                continue
            anchor = cache[(protocol, short_window, matched_seeds[0], model_name)]
            short_predictions, long_predictions = {}, {}
            for run_seed in matched_seeds:
                short_out = cache[(protocol, short_window, run_seed, model_name)]
                long_out = cache[(protocol, long_window, run_seed, model_name)]
                verify_aligned(anchor, short_out, f"{protocol}, {model_name}, {short_window}s")
                verify_aligned(anchor, long_out, f"{protocol}, {model_name}, {long_window}s")
                short_predictions[run_seed] = short_out["y_pred"]
                long_predictions[run_seed] = long_out["y_pred"]
            macro = cluster_bootstrap_seed_averaged_paired_macro_f1(
                anchor["y_true"], long_predictions, short_predictions,
                anchor["subject_groups"], labels=(0, 1, 2, 3),
                n_resamples=resamples, confidence=confirmatory_confidence,
                seed=args.seed + sum(ord(char) for char in model_name)
                + int(round(long_window * 100)),
            )
            context_rows.append({
                "protocol": protocol, "model": model_name,
                "short_window_s": short_window, "long_window_s": long_window,
                "seed_ids": ",".join(str(value) for value in matched_seeds),
                **macro, "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
            })
            for class_id, class_name in ((1, "S"), (2, "V"), (3, "F")):
                class_result = cluster_bootstrap_seed_averaged_paired_macro_f1(
                    anchor["y_true"], long_predictions, short_predictions,
                    anchor["subject_groups"], labels=(class_id,),
                    n_resamples=resamples, confidence=confirmatory_confidence,
                    seed=args.seed + class_id * 1000
                    + sum(ord(char) for char in model_name)
                    + int(round(long_window * 100)),
                )
                class_rows.append({
                    "protocol": protocol, "model": model_name,
                    "class": class_name, "class_id": class_id,
                    "short_window_s": short_window, "long_window_s": long_window,
                    "seed_ids": ",".join(str(value) for value in matched_seeds),
                    **class_result,
                    "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
                })
    if context_rows:
        context_frame = pd.DataFrame(context_rows)
        context_frame.to_csv(output / "context_gain_seed_averaged.csv", index=False)
        (output / "context_gain_seed_averaged.md").write_text(
            context_frame.to_markdown(index=False), encoding="utf-8"
        )
    if class_rows:
        class_frame = pd.DataFrame(class_rows)
        class_frame.to_csv(output / "context_class_gain_seed_averaged.csv", index=False)
        (output / "context_class_gain_seed_averaged.md").write_text(
            class_frame.to_markdown(index=False), encoding="utf-8"
        )

    efficiency_path = root / "efficiency.csv"
    if not efficiency_path.is_file():
        print("No efficiency.csv found. Scaling law fits were not generated.")
        return
    efficiency = pd.read_csv(efficiency_path)
    if "status" in efficiency.columns:
        efficiency = efficiency.loc[efficiency["status"] == "completed"]
    efficiency = efficiency.loc[efficiency["mode"] == "synthetic"].copy()
    if efficiency.empty:
        print("No completed synthetic efficiency rows were found.")
        return

    fits = []
    grouping = ["model", "attn_backend", "mamba_impl", "gpu", "batch"]
    for keys, group in efficiency.groupby(grouping, dropna=False):
        for measurement in ("latency_ms_median", "peak_mem_mb"):
            numeric = pd.to_numeric(group[measurement], errors="coerce")
            valid = group.loc[np.isfinite(numeric) & (numeric > 0)].copy()
            if valid.empty:
                continue
            valid[measurement] = pd.to_numeric(valid[measurement], errors="coerce")
            # Collapse repeated measurements at each length before selecting the three
            # largest distinct sequence lengths for the registered log-log fit.
            by_length = valid.groupby("tokens", as_index=False)[measurement].median()
            by_length = by_length.sort_values("tokens").tail(3)
            if len(by_length) < 3:
                continue
            fit = fit_loglog_slope(by_length["tokens"], by_length[measurement])
            fits.append({
                **dict(zip(grouping, keys)),
                "measurement": measurement, **fit,
                "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
            })
    if fits:
        fit_frame = pd.DataFrame(fits)
        fit_frame.to_csv(output / "scaling_law_fits.csv", index=False)
        (output / "scaling_law_fits.md").write_text(
            fit_frame.to_markdown(index=False), encoding="utf-8"
        )
        print(f"Saved {len(fit_frame)} scaling fits, each using three distinct sequence lengths.")
    else:
        print("No three length scaling series were available.")


if __name__ == "__main__":
    main()
