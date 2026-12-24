"""Print exact trainable parameter counts for the registered four-model setup."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgstudy.models.factory import assert_parameter_match, build_model
from ecgstudy.utils import get_git_commit, load_yaml, sha256_file, utc_timestamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", default="results/metadata/parameter_match.json")
    args = parser.parse_args()
    config = load_yaml(args.config)
    models = {
        name: build_model(name, config, num_classes=int(config['model']['num_classes']))
        for name in ("bilstm", "transformer", "mamba", "hybrid")
    }
    report = assert_parameter_match(
        models,
        tolerance=float(config["model"]["parameter_match_tolerance"]),
        hard_limit=float(config["model"]["parameter_match_hard_limit"]),
    )
    report["timestamp"] = utc_timestamp()
    report["git_commit"] = get_git_commit()
    report["config"] = args.config
    report["config_sha256"] = sha256_file(args.config)
    tolerance = float(config["model"]["parameter_match_tolerance"])
    report["status"] = (
        "PASS" if float(report["relative_spread"]) <= tolerance else "HARD_LIMIT_ONLY"
    )
    print(json.dumps(report, indent=2))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if float(report["relative_spread"]) > tolerance:
        raise SystemExit(
            "Parameter spread exceeds the target tolerance. Do not launch experiments."
        )


if __name__ == "__main__":
    main()
