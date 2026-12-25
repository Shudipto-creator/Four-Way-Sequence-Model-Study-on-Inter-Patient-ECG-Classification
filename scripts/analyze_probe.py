"""Paired, subject-clustered comparisons for the synthetic exact-recall probe."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.probe import verify_probe_sequence_alignment
from ecgstudy.stats import (
    bootstrap_seed_averaged_accuracy_multiway,
)
from ecgstudy.utils import (
    get_git_commit, load_yaml, utc_timestamp, validate_artifact_revision,
)


def model_family(name: str) -> str:
    value = str(name).lower()
    if "hybrid" in value:
        return "hybrid"
    if "transformer" in value:
        return "transformer"
    if "mamba" in value:
        return "mamba"
    if "bilstm" in value or "lstm" in value:
        return "bilstm"
    return value


def load_prediction(row: pd.Series) -> dict:
    path = Path(str(row["predictions_file"]))
    if not path.is_file():
        raise FileNotFoundError(f"Missing probe prediction file: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "y_true", "y_pred", "subject_groups", "key_subject_groups",
            "filler_subject_groups", "key_records", "key_samples",
            "filler_records", "filler_samples",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} lacks arrays: {sorted(missing)}")
        return {name: archive[name].copy() for name in required}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261216)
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
            f"Confirmatory probe analysis requires at least {confirmatory_resamples} resamples."
        )
    resamples = max(
        confirmatory_resamples,
        int(args.resamples) if args.resamples is not None else confirmatory_resamples,
    )

    root = Path(args.results)
    ledger_path = root / "probe.csv"
    if not ledger_path.is_file():
        print("probe.csv is missing. No paired probe analysis was generated.")
        return
    ledger = pd.read_csv(ledger_path)
    required = {
        "run_id", "model", "variant", "protocol", "d_beats", "seed",
        "predictions_file", "config_sha256", "git_commit",
    }
    missing = required - set(ledger.columns)
    if missing:
        raise ValueError(f"probe.csv is missing fields: {sorted(missing)}")
    if ledger.empty:
        print("probe.csv has no measured rows.")
        return

    ledger = ledger.copy()
    validate_artifact_revision(ledger, "recall probe ledger")
    config_hashes = set(ledger["config_sha256"].dropna().astype(str))
    if len(config_hashes) != 1:
        raise RuntimeError(
            f"Recall probe results mix configuration hashes: {sorted(config_hashes)}."
        )
    ledger["model_family"] = ledger["model"].map(model_family)
    cache = {}
    for _, row in ledger.iterrows():
        key = (
            str(row["protocol"]),
            int(row["d_beats"]),
            int(row["seed"]),
            str(row["model_family"]),
            str(row["variant"]),
        )
        if key in cache:
            raise ValueError(f"Duplicate probe row for {key}")
        cache[key] = load_prediction(row)

    comparisons = []
    grouped = ledger.groupby(["protocol", "d_beats"], dropna=False)
    comparison_specs = [
        ("transformer", "full", "mamba", "full", "H4, Transformer versus Mamba"),
        ("hybrid", "full", "transformer", "full", "H5a, full Hybrid versus Transformer"),
        ("hybrid", "local_only", "mamba", "full", "H5b, local only Hybrid versus Mamba"),
        ("hybrid", "summary_only", "transformer", "full", "summary only Hybrid versus Transformer"),
        ("hybrid", "no_gate", "mamba", "full", "no gate Hybrid versus Mamba"),
        ("hybrid", "mamba_only", "mamba", "full", "Mamba only Hybrid versus Mamba"),
        ("hybrid", "attention_only", "transformer", "full", "attention only Hybrid versus Transformer"),
    ]

    for (protocol, distance), group in grouped:
        present = {
            (row["model_family"], row["variant"], int(row["seed"]))
            for _, row in group.iterrows()
        }
        for family_a, variant_a, family_b, variant_b, label in comparison_specs:
            seeds_a = {
                seed for family, variant, seed in present
                if family == family_a and variant == variant_a
            }
            seeds_b = {
                seed for family, variant, seed in present
                if family == family_b and variant == variant_b
            }
            matched = sorted(seeds_a & seeds_b)
            if not matched:
                continue
            predictions_a, predictions_b = {}, {}
            anchor = cache[(protocol, int(distance), matched[0], family_a, variant_a)]
            for run_seed in matched:
                output_a = cache[(protocol, int(distance), run_seed, family_a, variant_a)]
                output_b = cache[(protocol, int(distance), run_seed, family_b, variant_b)]
                verify_probe_sequence_alignment(
                    anchor, output_a,
                    f"{protocol}, distance={distance}, {family_a}/{variant_a}, seed={run_seed}",
                )
                verify_probe_sequence_alignment(
                    anchor, output_b,
                    f"{protocol}, distance={distance}, {family_b}/{variant_b}, seed={run_seed}",
                )
                predictions_a[run_seed] = output_a["y_pred"].astype(np.int64)
                predictions_b[run_seed] = output_b["y_pred"].astype(np.int64)
            result = cluster_seed_bootstrap_paired_accuracy_multiway(
                anchor["y_true"].astype(np.int64),
                predictions_a,
                predictions_b,
                anchor["key_subject_groups"].astype(str),
                anchor["filler_subject_groups"].astype(str),
                n_resamples=resamples,
                confidence=confirmatory_confidence,
                seed=args.seed + int(distance)
                + sum(ord(char) for char in label),
            )
            comparisons.append({
                "protocol": protocol,
                "d_beats": int(distance),
                "comparison": label,
                "model_a": family_a,
                "variant_a": variant_a,
                "model_b": family_b,
                "variant_b": variant_b,
                "seed_ids": ",".join(str(value) for value in matched),
                **result,
                "timestamp": utc_timestamp(),
                "git_commit": get_git_commit(),
            })

    output = root / "statistics"
    output.mkdir(parents=True, exist_ok=True)

    single_model_rows = []
    for (protocol, distance, model_family_name, variant), _ in ledger.groupby(
        ["protocol", "d_beats", "model_family", "variant"], dropna=False
    ):
        selected_rows = ledger.loc[
            (ledger["protocol"].astype(str) == str(protocol))
            & (pd.to_numeric(ledger["d_beats"], errors="coerce") == int(distance))
            & (ledger["model_family"] == model_family_name)
            & (ledger["variant"] == variant)
        ]
        seeds = sorted({int(value) for value in selected_rows["seed"].tolist()})
        if not seeds:
            continue
        anchor_prediction = cache[
            (str(protocol), int(distance), seeds[0], str(model_family_name), str(variant))
        ]
        predictions = {}
        for run_seed in seeds:
            current = cache[
                (str(protocol), int(distance), run_seed, str(model_family_name), str(variant))
            ]
            verify_probe_sequence_alignment(
                anchor_prediction, current,
                f"{protocol}, distance={distance}, {model_family_name}/{variant}, seed={run_seed}",
            )
            predictions[run_seed] = current["y_pred"].astype(np.int64)
        interval = bootstrap_seed_averaged_accuracy_multiway(
            anchor_prediction["y_true"].astype(np.int64),
            predictions,
            anchor_prediction["key_subject_groups"].astype(str),
            anchor_prediction["filler_subject_groups"].astype(str),
            n_resamples=resamples,
            confidence=confirmatory_confidence,
            seed=args.seed + int(distance)
            + sum(ord(char) for char in str(model_family_name) + str(variant)),
        )
        single_model_rows.append({
            "protocol": protocol,
            "d_beats": int(distance),
            "model": model_family_name,
            "variant": variant,
            "seed_ids": ",".join(str(value) for value in seeds),
            **interval,
            "timestamp": utc_timestamp(),
            "git_commit": get_git_commit(),
        })
    if single_model_rows:
        single_frame = pd.DataFrame(single_model_rows)
        single_frame.to_csv(output / "probe_accuracy_seed_averaged.csv", index=False)
        (output / "probe_accuracy_seed_averaged.md").write_text(
            single_frame.to_markdown(index=False), encoding="utf-8"
        )

    if not comparisons:
        print("No complete paired probe comparisons were available.")
        return
    frame = pd.DataFrame(comparisons)
    frame.to_csv(output / "probe_pairwise_accuracy.csv", index=False)
    (output / "probe_pairwise_accuracy.md").write_text(
        frame.to_markdown(index=False), encoding="utf-8"
    )
    print(
        f"Saved {len(frame)} paired sequence comparisons. "
        "Each pairwise interval uses a crossed dyadic patient and training-seed bootstrap. "
        "Shared patient multiplicities are applied across KEY and filler roles, and the "
        "same resampled seed IDs are used for both models."
    )


if __name__ == "__main__":
    main()
