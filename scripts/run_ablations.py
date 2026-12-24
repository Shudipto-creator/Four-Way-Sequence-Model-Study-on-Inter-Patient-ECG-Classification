"""Run and resume the registered hybrid ablation matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from ecgstudy.experiment import run_mitbih_condition
from ecgstudy.resume import config_fingerprint, validate_completed_run
from ecgstudy.utils import get_git_commit, load_config_with_overrides, load_yaml


DEFAULT_VARIANTS = [
    "local_only", "summary_only", "no_gate", "mamba_only", "attention_only",
]


def write_override(root: Path, tag: str, override: dict) -> Path:
    target = root / f"{tag}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(override, sort_keys=True),
        encoding="utf-8",
    )
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--variants", nargs="+", choices=DEFAULT_VARIANTS, default=DEFAULT_VARIANTS
    )
    parser.add_argument("--local-radii", nargs="*", type=int, default=[])
    parser.add_argument("--summary-tokens", nargs="*", type=int, default=[])
    parser.add_argument("--gates", nargs="*", choices=["scalar", "per_channel"], default=[])
    parser.add_argument("--summary-pools", nargs="*", choices=["mean", "max"], default=[])
    args = parser.parse_args()

    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    if protocol != "strict_subject":
        raise ValueError("Registered hybrid ablations must use strict_subject.")
    if any(value < 1 for value in args.local_radii + args.summary_tokens):
        raise ValueError("Local radii and summary token counts must be positive.")
    runs_path = Path(config["paths"]["results"]) / "runs.csv"
    override_root = Path(config["paths"]["results"]) / "experiment_overrides"
    completed = []

    experiments = []
    for variant in args.variants:
        experiments.append((variant, variant, None))
    for radius in args.local_radii:
        tag = f"radius{radius}"
        experiments.append((tag, "full", {"model": {"hybrid": {"local_radius": radius}}}))
    for count in args.summary_tokens:
        tag = f"summary{count}"
        experiments.append((tag, "full", {"model": {"hybrid": {"summary_tokens": count}}}))
    for gate in args.gates:
        tag = f"gate_{gate}"
        experiments.append((tag, "full", {"model": {"hybrid": {"gate": gate}}}))
    for pool in args.summary_pools:
        tag = f"pool_{pool}"
        experiments.append((tag, "full", {"model": {"hybrid": {"summary_pool": pool}}}))

    seen_tags = set()
    for tag, model_variant, override in experiments:
        if tag in seen_tags:
            raise ValueError(f"Duplicate ablation tag: {tag}")
        seen_tags.add(tag)
        for seed in args.seeds:
            run_id = (
                f"mitbih_hybrid_{args.window:g}s_seed{seed}_"
                f"{protocol}_{tag}"
            )
            override_path = write_override(override_root, tag, override) if override else None
            effective_config = load_config_with_overrides(args.config, override_path)
            is_complete = validate_completed_run(
                runs_path.parent,
                run_id,
                get_git_commit(),
                config_fingerprint(effective_config),
                checkpoint_root=effective_config["paths"]["checkpoints"],
            )
            if is_complete:
                print(f"Skipping verified completed ablation {run_id}")
                continue
            result = run_mitbih_condition(
                args.config,
                model_name="hybrid",
                window_seconds=args.window,
                seed=seed,
                variant=model_variant,
                override_path=override_path,
                experiment_tag=tag if override else None,
            )
            completed.append({"run_id": run_id, "tag": tag, "seed": seed})
            print(json.dumps({
                "completed_ablation": run_id,
                "result_summary": result,
            }, indent=2, default=str))

    print(json.dumps({"new_ablation_runs": completed}, indent=2))


if __name__ == "__main__":
    main()
