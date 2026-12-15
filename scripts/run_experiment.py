"""Train one MIT-BIH condition or execute the synthetic CPU demo."""
from __future__ import annotations
import argparse
import json
from ecgstudy.experiment import run_demo, run_mitbih_condition

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", choices=["bilstm", "transformer", "mamba", "hybrid", "all"], default="all")
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--override", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        result = run_demo(seed=17)
        print(json.dumps(result, indent=2, default=str))
        return
    models = ["bilstm", "transformer", "mamba", "hybrid"] if args.model == "all" else [args.model]
    for model in models:
        result = run_mitbih_condition(
            args.config, model, args.window, args.seed, args.variant,
            override_path=args.override, experiment_tag=args.tag,
        )
        print(json.dumps(result, indent=2, default=str))

if __name__ == "__main__":
    main()
