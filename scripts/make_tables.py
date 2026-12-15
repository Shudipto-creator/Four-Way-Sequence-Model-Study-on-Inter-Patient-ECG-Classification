"""Generate report tables only from recorded experimental CSV rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    root = Path(args.results)
    output = root / "tables"
    output.mkdir(parents=True, exist_ok=True)
    runs_path = root / "runs.csv"
    if not runs_path.exists():
        print("No runs.csv found. No experimental table was generated.")
        return

    runs = pd.read_csv(runs_path)
    if runs.empty:
        print("runs.csv contains only its header. No experimental table was generated.")
        return

    required = {
        "protocol", "dataset", "model", "window_s", "seed", "test_primary_metric",
        "test_macro_f1_5", "sampling_rate_hz",
    }
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"runs.csv missing columns: {sorted(missing)}")

    measured = runs.dropna(subset=["test_primary_metric"]).copy()
    measured = measured.loc[measured["test_primary_metric"].astype(str) != ""]
    if measured.empty:
        print("No completed runs with primary test metrics. No table was generated.")
        return

    group_columns = ["protocol", "dataset", "model", "variant", "window_s", "sampling_rate_hz"]
    summary = measured.groupby(group_columns, dropna=False)["test_primary_metric"].agg(
        ["count", "mean", "std"]
    ).reset_index()
    summary.to_csv(output / "T4_primary_results.csv", index=False)
    (output / "T4_primary_results.md").write_text(
        summary.to_markdown(index=False), encoding="utf-8"
    )

    f1_rows = measured.dropna(subset=["test_macro_f1_5"]).copy()
    if not f1_rows.empty:
        f1_summary = f1_rows.groupby(group_columns, dropna=False)["test_macro_f1_5"].agg(
            ["count", "mean", "std"]
        ).reset_index()
        f1_summary.to_csv(output / "T5_macro_f1_results.csv", index=False)

    per_class = [column for column in ("f1_N", "f1_S", "f1_V", "f1_F", "f1_Q")
                 if column in measured.columns]
    mitbih_rows = measured.loc[measured["dataset"] == "MIT-BIH"]
    if per_class and not mitbih_rows.empty:
        mitbih_rows.groupby(
            ["protocol", "model", "variant", "window_s"], dropna=False
        )[per_class].agg(["mean", "std"]).to_csv(output / "T6_mitbih_per_class.csv")

    print(f"Generated tables from {len(measured)} measured run rows in {output}")


if __name__ == "__main__":
    main()
