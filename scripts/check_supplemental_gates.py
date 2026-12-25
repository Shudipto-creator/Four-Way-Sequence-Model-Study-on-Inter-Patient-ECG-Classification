"""Verify all supplemental gates before a full experiment matrix starts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    SUPPLEMENTAL_TIER_WINDOWS,
    load_supplemental_gates,
    load_supplemental_learning_rates,
    validate_rr_feature_artifacts,
)
from ecgstudy.utils import get_git_commit, load_yaml, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--tier", choices=sorted(SUPPLEMENTAL_TIER_WINDOWS), required=True)
    parser.add_argument("--learning-rates", default="configs/supplemental_learning_rates.json")
    args = parser.parse_args()

    config = load_yaml(args.config)
    protocol = str(config.get("protocol", "strict_subject"))
    index_path = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    validate_g1_data_approval(args.config, config, index_path)
    rr_artifacts = validate_rr_feature_artifacts(args.config, config, index_path)
    g5, g5_path, g5_hash = load_supplemental_gates(
        args.config, config, rr_artifacts, require_approved=True
    )
    if g5.get("approved_tier") != args.tier:
        raise RuntimeError(
            f"Requested supplemental tier {args.tier} does not match approved G5 tier "
            f"{g5.get('approved_tier')}."
        )
    learning_rates, lr_hash = load_supplemental_learning_rates(
        args.learning_rates, args.config, rr_artifacts
    )
    if learning_rates.get("status") != "validation_selected":
        raise RuntimeError("Supplemental learning rates are not marked validation selected.")
    if learning_rates.get("test_records_touched") is not False:
        raise RuntimeError("Supplemental learning rate selection must not touch test records.")
    if learning_rates.get("g5_report_sha256") != g5_hash:
        raise RuntimeError("Supplemental learning rates were selected against stale G5 evidence.")
    if set(learning_rates.get("models", {})) != set(SUPPLEMENTAL_MODEL_NAMES):
        raise RuntimeError("Supplemental learning rate file does not cover every model.")

    print(json.dumps({
        "status": "ready_for_supplemental_matrix",
        "source_revision": get_git_commit(),
        "config_sha256": sha256_file(args.config),
        "tier": args.tier,
        "tier_windows_seconds": list(SUPPLEMENTAL_TIER_WINDOWS[args.tier]),
        "g5_report": str(g5_path),
        "g5_report_sha256": g5_hash,
        "learning_rate_file": str(args.learning_rates),
        "learning_rate_file_sha256": lr_hash,
        "selected_learning_rates": {
            name: learning_rates["models"][name]["learning_rate"]
            for name in SUPPLEMENTAL_MODEL_NAMES
        },
        "rr_feature_metadata_sha256": rr_artifacts["metadata_sha256"],
        "rr_feature_split_hashes": {
            split: item["sha256"]
            for split, item in rr_artifacts["split_artifacts"].items()
        },
        "rr_features": "Training only median and IQR scaling; future RR oracle and offline.",
        "test_records_touched": False,
    }, indent=2))


if __name__ == "__main__":
    main()
