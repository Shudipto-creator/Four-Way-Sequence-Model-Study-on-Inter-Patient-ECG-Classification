"""Approve the supplemental G4 compute budget after measured GPU review."""
from __future__ import annotations

import argparse
import json

from ecgstudy.supplemental import (
    calculate_supplemental_upper_bounds,
    load_supplemental_context,
    read_supplemental_gate,
    write_supplemental_gate,
)
from ecgstudy.utils import get_hardware_info, utc_timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()

    reason = args.reason.strip()
    if len(reason) < 30:
        raise ValueError("Provide a measured GPU budget rationale of at least 30 characters.")

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    measured = read_supplemental_gate(
        context, "G4_compute", expected_status="measured_not_approved"
    )
    hardware = measured.get("hardware", {})
    gpu_name = str(hardware.get("gpu", "")).strip()
    if not gpu_name or gpu_name.upper() == "CPU":
        raise ValueError("G4 approval requires measured CUDA GPU timing.")
    if measured.get("test_records_touched") is not False:
        raise ValueError("G4 compute measurement must not inspect test records.")
    if tuple(measured.get("models", ())) != context["models"]:
        raise ValueError("G4 timing report does not contain the exact registered model set.")
    if measured.get("contexts_by_model") != {
        name: list(__import__("ecgstudy.supplemental", fromlist=["supplemental_context_keys"]).supplemental_context_keys(context, name))
        for name in context["models"]
    }:
        raise ValueError("G4 timing context map differs from the supplemental configuration.")

    base_training = context["base_config"]["training"]
    estimate = calculate_supplemental_upper_bounds(
        measured,
        max_epochs=int(base_training["max_epochs"]),
        seed_count=len(context["seeds"]),
        lr_count=len(context["learning_rate_grid"]),
    )
    approved = {
        "status": "approved_after_measured_budget_review",
        "approved_at_utc": utc_timestamp(),
        "approval_reason": reason,
        "approved_by_source_revision": context["git_commit"],
        "measured_report_timestamp": measured.get("timestamp"),
        "measured_report_sha256": __import__("hashlib").sha256(
            json.dumps(measured, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "max_epochs": int(base_training["max_epochs"]),
        "seed_count": len(context["seeds"]),
        "learning_rate_count": len(context["learning_rate_grid"]),
        "estimate": estimate,
        "hardware": hardware,
        "test_records_touched": False,
        "parameter_matching_claim": False,
        "interpretation": (
            "The supplemental models are separate diagnostic controls. Their capacity is "
            "reported, not matched to the four primary sequence families."
        ),
    }
    path = write_supplemental_gate(context, "G4_approval", approved)
    print(json.dumps({
        "status": approved["status"],
        "gate": str(path),
        "unique_fitted_conditions": estimate["unique_fitted_condition_count"],
        "training_upper_bound_hours": estimate["main_matrix_seconds_upper_bound"] / 3600.0,
        "learning_rate_selection_upper_bound_hours": (
            estimate["learning_rate_selection_seconds_upper_bound"] / 3600.0
        ),
        "approval_reason": reason,
    }, indent=2))


if __name__ == "__main__":
    main()
