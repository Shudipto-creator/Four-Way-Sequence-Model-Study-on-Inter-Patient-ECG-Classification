"""Paired patient-clustered tests for the registered hybrid ablations."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.stats import (
    cluster_bootstrap_paired_macro_f1,
    verify_prediction_alignment,
)
from ecgstudy.utils import get_git_commit, utc_timestamp, validate_artifact_revision


ABLATIONS = [
    "local_only",
    "summary_only",
    "no_gate",
    "mamba_only",
    "attention_only",
]


def load_predictions(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved predictions: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"y_true", "y_pred", "subject_groups", "records", "samples"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        return {
            "y_true": archive["y_true"].astype(np.int64),
            "y_pred": archive["y_pred"].astype(np.int64),
            "subject_groups": archive["subject_groups"].astype(str),
            "records": archive["records"].astype(np.int64),
            "samples": archive["samples"].astype(np.int64),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    root = Path(args.results)
    run_file = root / "runs.csv"
    if not run_file.is_file():
        raise FileNotFoundError("No runs.csv ledger exists.")
    runs = pd.read_csv(run_file)
    required = {"run_id", "dataset", "protocol", "model", "variant", "window_s", "seed"}
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"runs.csv is missing required columns: {sorted(missing)}")
    runs = runs.loc[runs["dataset"] == "MIT-BIH"]
    validate_artifact_revision(runs, "MIT-BIH ablation run ledger")
    output_rows = []

    for (protocol, window, seed), group in runs.groupby(
        ["protocol", "window_s", "seed"], dropna=False
    ):
        hybrid_rows = group.loc[
            group["run_id"].astype(str).str.contains("_hybrid_", case=False, regex=False)
        ]
        full_rows = hybrid_rows.loc[hybrid_rows["variant"] == "full"]
        if len(full_rows) != 1:
            continue
        full_row = full_rows.iloc[0]
        full = load_predictions(root / "preds" / f"{full_row['run_id']}.npz")

        for variant in ABLATIONS:
            variant_rows = hybrid_rows.loc[hybrid_rows["variant"] == variant]
            if len(variant_rows) != 1:
                continue
            ablation_row = variant_rows.iloc[0]
            ablation = load_predictions(
                root / "preds" / f"{ablation_row['run_id']}.npz"
            )
            verify_prediction_alignment(
                full, ablation,
                f"{protocol}, {window}s, seed {seed}, full versus {variant}",
            )
            full_parameters = pd.to_numeric(
                pd.Series([full_row.get("params")]), errors="coerce"
            ).iloc[0]
            ablation_parameters = pd.to_numeric(
                pd.Series([ablation_row.get("params")]), errors="coerce"
            ).iloc[0]
            if (
                not np.isfinite(full_parameters) or full_parameters <= 0
                or not np.isfinite(ablation_parameters) or ablation_parameters <= 0
            ):
                raise ValueError(
                    f"Missing or invalid parameter counts for full versus {variant}: "
                    f"{full_row['run_id']} and {ablation_row['run_id']}"
                )

            bootstrap = cluster_bootstrap_paired_macro_f1(
                full["y_true"],
                full["y_pred"],
                ablation["y_pred"],
                full["subject_groups"],
                labels=(0, 1, 2, 3),
                n_resamples=args.resamples,
                confidence=0.95,
                seed=int(seed) + sum(ord(char) for char in variant),
            )
            output_rows.append({
                "protocol": protocol,
                "window_s": window,
                "seed": seed,
                "reference_variant": "full",
                "comparison_variant": variant,
                "full_trainable_parameters": int(full_parameters),
                "ablation_trainable_parameters": int(ablation_parameters),
                "ablation_to_full_parameter_ratio": float(
                    ablation_parameters / full_parameters
                ),
                "parameter_reduction_fraction": float(
                    1.0 - ablation_parameters / full_parameters
                ),
                "capacity_note": (
                    "Performance contrast includes the capacity change caused by "
                    "removing the ablated components; it is not a parameter matched "
                    "causal component effect."
                ),
                **bootstrap,
                "timestamp": utc_timestamp(),
                "git_commit": get_git_commit(),
            })

    if not output_rows:
        print("No complete full versus ablation prediction pairs were available.")
        return
    output_dir = root / "statistics"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(output_rows)
    frame.to_csv(output_dir / "hybrid_ablations_bootstrap.csv", index=False)
    (output_dir / "hybrid_ablations_bootstrap.md").write_text(
        frame.to_markdown(index=False), encoding="utf-8"
    )
    print(
        f"Saved {len(frame)} paired patient-clustered full versus ablation comparisons. "
        "Intervals are per seed and unadjusted for multiplicity. "
        "The table reports actual trainable parameter counts and capacity changes."

    )


if __name__ == "__main__":
    main()
