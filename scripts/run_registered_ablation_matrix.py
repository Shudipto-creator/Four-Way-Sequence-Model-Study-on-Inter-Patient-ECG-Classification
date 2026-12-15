"""Run the registered non-hybrid ablations and architecture sensitivity checks."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

from ecgstudy.experiment import run_mitbih_condition
from ecgstudy.utils import load_yaml


MODELS = ("bilstm", "transformer", "mamba", "hybrid")


def read_completed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row.get("run_id", "") for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--tier", choices=["A", "B", "C"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--window", type=float, default=3.0)
    args = parser.parse_args()

    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    if protocol != "strict_subject":
        raise ValueError("The registered ablation matrix requires strict_subject.")
    results_root = Path(config["paths"]["results"])
    ledger = results_root / "runs.csv"
    override_root = results_root / "experiment_overrides"
    completed = read_completed(ledger)

    experiments = []
    # P1: remove class weighting and isolate the center readout.
    for model in MODELS:
        experiments.append((
            model, "unweighted",
            {"training": {"class_weighting": "none"}},
        ))
        experiments.append((
            model, "center_only",
            {"model": {"readout": "center"}},
        ))

    # P3: test causal state-space processing against the registered bidirectional model.
    experiments.extend([
        ("mamba", "causal", {"model": {"mamba": {"bidirectional": False}}}),
        ("hybrid", "causal_mamba", {"model": {"hybrid": {"bidirectional_mamba": False}}}),
    ])

    # P4: vary depth while holding the input pipeline and training protocol fixed.
    if args.tier == "A":
        for model in MODELS:
            section = {"bilstm": "lstm", "transformer": "transformer",
                       "mamba": "mamba", "hybrid": "hybrid"}[model]
            for depth in (2, 4):
                experiments.append((
                    model, f"depth{depth}",
                    {"model": {section: {"layers": depth}}},
                ))
        # Change temporal resolution uniformly for every family.
        for patch_size in (4, 16):
            for model in MODELS:
                experiments.append((
                    model, f"patch{patch_size}",
                    {"model": {"patch_size": patch_size}},
                ))

    new_runs = []
    for model, tag, override in experiments:
        override_path = override_root / f"{model}_{tag}.yaml"
        override_path.parent.mkdir(parents=True, exist_ok=True)
        override_path.write_text(yaml.safe_dump(override, sort_keys=True), encoding="utf-8")
        for seed in args.seeds:
            run_id = (
                f"mitbih_{model}_{args.window:g}s_seed{seed}_{protocol}_{tag}"
            )
            if run_id in completed:
                print(f"Skipping completed ablation {run_id}")
                continue
            result = run_mitbih_condition(
                args.config,
                model_name=model,
                window_seconds=args.window,
                seed=seed,
                variant="full",
                override_path=override_path,
                experiment_tag=tag,
            )
            completed.add(run_id)
            new_runs.append({"run_id": run_id, "model": model, "tag": tag, "seed": seed})
            print(json.dumps({
                "completed_ablation": run_id,
                "metrics": result["metrics"],
                "checkpoint": result["checkpoint"],
            }, indent=2, default=str))

    print(json.dumps({"new_ablation_runs": new_runs, "tier": args.tier}, indent=2))


if __name__ == "__main__":
    main()
