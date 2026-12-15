"""Upgrade older result ledgers while preserving original files and row values."""
from __future__ import annotations

import argparse
from pathlib import Path

from ecgstudy.utils import load_yaml, init_result_ledgers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--results", default=None)
    args = parser.parse_args()
    config = load_yaml(args.config)
    root = Path(args.results or config["paths"]["results"])
    before = {
        path.name: path.exists()
        for path in (
            root / "runs.csv",
            root / "efficiency.csv",
            root / "probe.csv",
        )
    }
    init_result_ledgers(root)
    print(f"Result ledgers are ready at {root}")
    for name, existed in before.items():
        backup = root / f"{name}.pre_schema_migration.bak"
        if existed and backup.is_file():
            print(f"Preserved the original {name} at {backup}")


if __name__ == "__main__":
    main()
