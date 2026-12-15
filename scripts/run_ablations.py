"""Run the registered hybrid ablations at a fixed MIT-BIH context length."""
from __future__ import annotations

import argparse
import json

from ecgstudy.experiment import run_mitbih_condition
from ecgstudy.utils import load_yaml


DEFAULT_VARIANTS = [
    "local_only",
    "summary_only",
    "no_gate",
    "mamba_only",
    "attention_only",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--variants", nargs="+", choices=DEFAULT_VARIANTS,
                        default=DEFAULT_VARIANTS)
    args = parser.parse_args()

    config = load_yaml(args.config)
    expected_protocol = config.get("protocol", "strict_subject")
    completed = []
    for variant in args.variants:
        for seed in args.seeds:
            result = run_mitbih_condition(
                args.config,
                model_name="hybrid",
                window_seconds=args.window,
                seed=seed,
                variant=variant,
            )
            completed.append({
                "run_id": result["run_id"],
                "variant": variant,
                "seed": seed,
                "protocol": expected_protocol,
                "best_epoch": result["training"]["best_epoch"],
                "validation_macro_f1": result["training"]["best_val_macro_f1"],
                "test_macro_f1_4": result["metrics"]["macro_f1_4"],
            })
            print(json.dumps(completed[-1], indent=2))

    print(json.dumps({"completed_ablation_runs": completed}, indent=2))


if __name__ == "__main__":
    main()
