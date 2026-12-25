"""Approve the independent G5 supplemental model compute budget."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ecgstudy.supplemental import (
    calculate_supplemental_upper_bounds,
    SUPPLEMENTAL_MODEL_NAMES,
    SUPPLEMENTAL_TIER_WINDOWS,
    SUPPLEMENTAL_WAVEFORM_MODELS,
    validate_rr_feature_artifacts,
    validate_supplemental_g5_report,
)
from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.utils import (
    get_git_commit,
    load_yaml,
    sha256_file,
    utc_timestamp,
    write_json_atomic,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=sorted(SUPPLEMENTAL_TIER_WINDOWS), required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--report",
        default="results/gates/G5_supplemental_compute.json",
    )
    args = parser.parse_args()

    reason = args.reason.strip()
    if len(reason) < 30:
        raise ValueError("Give a measured budget rationale of at least 30 characters.")

    config = load_yaml(args.config)
    protocol = str(config.get("protocol", "strict_subject"))
    processed = Path(config["paths"]["processed_data"])
    index_path = processed / f"mitbih_index_{protocol}.csv"
    validate_g1_data_approval(args.config, config, index_path)
    rr_artifacts = validate_rr_feature_artifacts(args.config, config, index_path)

    report_path = Path(args.report)
    if not report_path.is_file():
        raise FileNotFoundError(
            "Run scripts/measure_supplemental_baselines.py before G5 approval."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validate_supplemental_g5_report(
        report, args.config, config, require_approved=False
    )
    if report.get("status") != "measured_not_approved":
        raise ValueError("G5 report must be freshly measured and not previously approved.")
    if report.get("rr_feature_metadata_sha256") != rr_artifacts["metadata_sha256"]:
        raise ValueError("G5 report uses different RR artifacts. Rerun G5.")
    g1_path = Path(config["paths"]["results"]) / "gates" / "G1_data_approval.json"
    if report.get("g1_approval_sha256") != sha256_file(g1_path):
        raise ValueError("G5 report uses a different G1 approval. Rerun G5.")

    selected_windows = SUPPLEMENTAL_TIER_WINDOWS[args.tier]
    max_epochs = int(config["training"]["max_epochs"])
    seed_count = 5 if args.tier == "A" else 3
    learning_rate_grid = config["training"]["learning_rate_grid"]
    if not learning_rate_grid or any(
        not math.isfinite(float(value)) or float(value) <= 0
        for value in learning_rate_grid
    ):
        raise ValueError("The registered learning rate grid must contain positive finite values.")

    main_seconds = 0.0
    cell_estimates = {}
    for model_name in SUPPLEMENTAL_WAVEFORM_MODELS:
        for window in selected_windows:
            key = str(float(window))
            measurement = report["window_measurements"][model_name][key]
            seconds = float(measurement["epoch_time_s"]) * max_epochs * seed_count
            main_seconds += seconds
            cell_estimates[f"{model_name}_{window:g}s"] = seconds

    rr_measurement = report["window_measurements"]["rr_only"]["3.0"]
    rr_seconds = float(rr_measurement["epoch_time_s"]) * max_epochs * seed_count
    main_seconds += rr_seconds
    cell_estimates["rr_only_reference_3s"] = rr_seconds

    learning_rate_seconds = sum(
        float(report["models"][name]["epoch_time_s"])
        * max_epochs
        * len(learning_rate_grid)
        for name in SUPPLEMENTAL_MODEL_NAMES
    )
    hardware = report.get("hardware", {})
    if not hardware.get("gpu") or str(hardware["gpu"]).strip().upper() == "CPU":
        raise ValueError("G5 approval requires measured GPU hardware, not CPU timing.")

    report["tier_estimate"] = {
        "tier": args.tier,
        "selected_windows_seconds": list(selected_windows),
        "seed_count": seed_count,
        "maximum_epochs_assumed": max_epochs,
        "waveform_model_count": len(SUPPLEMENTAL_WAVEFORM_MODELS),
        "rr_only_reference_window_seconds": 3.0,
        "supplemental_training_seconds_upper_bound": main_seconds,
        "supplemental_training_hours_upper_bound": main_seconds / 3600.0,
        "learning_rate_selection_seconds_upper_bound": learning_rate_seconds,
        "learning_rate_selection_hours_upper_bound": learning_rate_seconds / 3600.0,
        "per_model_window_seconds": cell_estimates,
        "not_included": [
            "The four primary model families, which are covered by the separate G4 gate.",
            "Feature extraction and preprocessing time.",
            "Statistical bootstrap and report generation time.",
        ],
        "assumption": (
            "Uses measured one epoch training plus validation time, multiplied by "
            "the configured maximum epochs and registered seed count. This is an "
            "upper bound for the selected supplemental matrix, not a runtime guarantee."
        ),
    }
    report["approved_tier"] = args.tier
    report["approval_reason"] = reason
    report["approved_at_utc"] = utc_timestamp()
    report["approved_by_source_revision"] = get_git_commit()
    report["status"] = "approved_after_supplemental_budget_review"
    write_json_atomic(report_path, report)
    print(json.dumps({
        "status": report["status"],
        "approved_tier": args.tier,
        "selected_windows": list(selected_windows),
        "supplemental_training_upper_bound_hours": report["tier_estimate"][
            "supplemental_training_hours_upper_bound"
        ],
        "learning_rate_selection_upper_bound_hours": report["tier_estimate"][
            "learning_rate_selection_hours_upper_bound"
        ],
        "model_window_cells": cell_estimates,
        "not_included": report["tier_estimate"]["not_included"],
        "approval_reason": reason,
    }, indent=2))


if __name__ == "__main__":
    main()
