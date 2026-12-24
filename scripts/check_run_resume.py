"""Check whether one full experiment run is safe to skip during resumption."""
from __future__ import annotations

import argparse
from pathlib import Path

from ecgstudy.resume import (
    config_fingerprint,
    validate_completed_ptbxl_run,
    validate_completed_run,
)
from ecgstudy.utils import get_git_commit, load_config_with_overrides, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--results", default="results")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", choices=["MIT-BIH", "PTB-XL"], default="MIT-BIH")
    parser.add_argument("--override", default=None)
    args = parser.parse_args()

    if args.dataset == "PTB-XL":
        expected_hash = sha256_file(args.config)
        validator = validate_completed_ptbxl_run
        status = validator(
            Path(args.results), args.run_id, get_git_commit(), expected_hash
        )
    else:
        config = load_config_with_overrides(args.config, args.override)
        status = validate_completed_run(
            Path(args.results),
            args.run_id,
            get_git_commit(),
            config_fingerprint(config),
            checkpoint_root=config["paths"]["checkpoints"],
        )
    print("complete" if status else "new")


if __name__ == "__main__":
    main()
