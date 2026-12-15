"""Paired patient-clustered bootstrap comparisons from saved MIT-BIH predictions."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.stats import cluster_bootstrap_paired_macro_f1, fit_loglog_slope
from ecgstudy.utils import get_git_commit, utc_timestamp


def load_prediction(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file for completed run: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"y_true", "y_pred", "subject_groups"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing prediction arrays: {sorted(missing)}")
        return {
            "y_true": archive["y_true"].astype(np.int64),
            "y_pred": archive["y_pred"].astype(np.int64),
            "subject_groups": archive["subject_groups"].astype(str),
        }


def main():
    root = Path("results")
    run_path = root / "runs.csv"
    if not run_path.is_file():
        print("No run ledger found. Statistical comparisons were not generated.")
        return
    runs = pd.read_csv(run_path)
    required = {"run_id", "dataset", "protocol", "model", "window_s", "seed"}
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"runs.csv is missing columns: {sorted(missing)}")
    mitbih = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"] == "full")
    ].copy()
    if mitbih.empty:
        print("No MIT-BIH runs found. Statistical comparisons were not generated.")
        return

    prediction_root = root / "preds"
    records = []
    group_fields = ["protocol", "window_s", "seed"]
    for group_key, group in mitbih.groupby(group_fields, dropna=False):
        by_model = {}
        for _, row in group.iterrows():
            prediction_path = prediction_root / f"{row['run_id']}.npz"
            by_model[str(row["model"])] = load_prediction(prediction_path)
        for (model_a, output_a), (model_b, output_b) in itertools.combinations(
            sorted(by_model.items()), 2
        ):
            a, b = output_a, output_b
            if not np.array_equal(a["y_true"], b["y_true"]):
                raise ValueError(
                    f"Targets are not aligned for {group_key}: {model_a} vs {model_b}"
                )
            if not np.array_equal(a["subject_groups"], b["subject_groups"]):
                raise ValueError(
                    f"Patient groups are not aligned for {group_key}: {model_a} vs {model_b}"
                )
            result = cluster_bootstrap_paired_macro_f1(
                a["y_true"], a["y_pred"], b["y_pred"], a["subject_groups"],
                labels=(0, 1, 2, 3), n_resamples=2000, confidence=0.95,
                seed=int(group_key[2]) + sum(ord(char) for char in model_a + model_b),
            )
            records.append({
                "protocol": group_key[0],
                "window_s": group_key[1],
                "seed": group_key[2],
                "model_a": model_a,
                "model_b": model_b,
                **result,
                "timestamp": utc_timestamp(),
                "git_commit": get_git_commit(),
            })

    if not records:
        print("No aligned model pairs were available.")
        return
    output = root / "statistics"
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "paired_patient_bootstrap.csv", index=False)
    (output / "paired_patient_bootstrap.md").write_text(
        frame.to_markdown(index=False), encoding="utf-8"
    )
    print(
        f"Saved {len(frame)} paired patient-cluster bootstrap comparisons. "
        "Intervals are per-seed and unadjusted for multiple pairwise tests."
    )

    efficiency_path = root / "efficiency.csv"
    if efficiency_path.is_file():
        efficiency = pd.read_csv(efficiency_path)
        if "status" in efficiency.columns:
            efficiency = efficiency.loc[efficiency["status"] == "completed"]
        efficiency = efficiency.loc[efficiency["mode"] == "synthetic"]
        fits = []
        grouping = ["model", "attn_backend", "mamba_impl", "gpu", "batch"]
        for keys, group in efficiency.groupby(grouping, dropna=False):
            group = group.sort_values("tokens")
            for measurement in ("latency_ms_median", "peak_mem_mb"):
                valid = group.loc[
                    np.isfinite(pd.to_numeric(group[measurement], errors="coerce"))
                    & (pd.to_numeric(group[measurement], errors="coerce") > 0)
                ].tail(3)
                if len(valid) < 3:
                    continue
                fit = fit_loglog_slope(valid["tokens"], valid[measurement])
                fits.append({
                    **dict(zip(grouping, keys)),
                    "measurement": measurement,
                    **fit,
                    "timestamp": utc_timestamp(),
                    "git_commit": get_git_commit(),
                })
        if fits:
            fit_frame = pd.DataFrame(fits)
            fit_frame.to_csv(output / "scaling_law_fits.csv", index=False)
            (output / "scaling_law_fits.md").write_text(
                fit_frame.to_markdown(index=False), encoding="utf-8"
            )
            print(f"Saved {len(fit_frame)} log-log scaling fits using up to the three largest completed points.")
        else:
            print("No three-point completed efficiency series was available for scaling fits.")
    else:
        print("No efficiency.csv found. Scaling-law fits were not generated.")


if __name__ == "__main__":
    main()
