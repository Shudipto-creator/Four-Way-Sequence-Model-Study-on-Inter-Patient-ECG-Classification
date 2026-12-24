"""Check whether one full experiment run is safe to skip during resumption."""
from __future__ import annotations

import argparse
from pathlib import Path

from ecgstudy.resume import config_fingerprint, validate_completed_run
from ecgstudy.utils import get_git_commit, load_config_with_overrides


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--results", default="results")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    config = load_config_with_overrides(args.config)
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
