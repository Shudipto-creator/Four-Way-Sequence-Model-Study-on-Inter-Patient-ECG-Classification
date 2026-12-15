"""Generate report tables only from recorded experimental CSV rows."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def main():
    root = Path("results")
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
    required = {"protocol", "dataset", "model", "window_s", "seed", "test_macro_f1_4"}
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"runs.csv missing columns: {sorted(missing)}")
    measured = runs.dropna(subset=["test_macro_f1_4"]).copy()
    if measured.empty:
        print("No completed runs with test metrics. No table was generated.")
        return
    summary = measured.groupby(
        ["protocol", "dataset", "model", "window_s"], dropna=False
    )["test_macro_f1_4"].agg(["count", "mean", "std"]).reset_index()
    summary.to_csv(output / "T4_main_results.csv", index=False)
    (output / "T4_main_results.md").write_text(summary.to_markdown(index=False), encoding="utf-8")
    per_class = [c for c in ("f1_N", "f1_S", "f1_V", "f1_F", "f1_Q") if c in measured.columns]
    if per_class:
        measured.groupby(
            ["protocol", "dataset", "model", "window_s"], dropna=False
        )[per_class].agg(["mean", "std"]).to_csv(output / "T5_per_class.csv")
    print(f"Generated tables from {len(measured)} measured run rows in {output}")

if __name__ == "__main__":
    main()
