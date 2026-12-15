"""Run fixed-context hybrid ablations, skipping run IDs already in the ledger."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ecgstudy.experiment import run_mitbih_condition
from ecgstudy.utils import load_yaml


DEFAULT_VARIANTS = [
    "local_only", "summary_only", "no_gate", "mamba_only", "attention_only",
]


def existing_run_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row.get("run_id", "") for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--variants", nargs="+", choices=DEFAULT_VARIANTS, default=DEFAULT_VARIANTS
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    if protocol != "strict_subject":
        raise ValueError("Registered hybrid ablations must use the strict_subject protocol.")
    runs_path = Path(config["paths"]["results"]) / "runs.csv"
    existing = existing_run_ids(runs_path)
    completed = []

    for variant in args.variants:
        for seed in args.seeds:
            run_id = (
                f"mitbih_hybrid_{args.window:g}s_seed{seed}_"
                f"{protocol}_{variant}"
            )
            if run_id in existing:
                print(f"Skipping completed ablation {run_id}")
                continue
            result = run_mitbih_condition(
                args.config,
                model_name="hybrid",
                window_seconds=args.window,
                seed=seed,
                variant=variant,
            )
            completed.append({"run_id": run_id, "variant": variant, "seed": seed})
            existing.add(run_id)
            print(json.dumps({
                "completed_ablation": run_id,
                "result_summary": result,
            }, indent=2, default=str))

    print(json.dumps({"new_ablation_runs": completed}, indent=2))


if __name__ == "__main__":
    main()
