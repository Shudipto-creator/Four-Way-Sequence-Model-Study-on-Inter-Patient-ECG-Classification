"""Approve the supplemental G4 compute budget after measured GPU review."""
from __future__ import annotations

import argparse
import json

from ecgstudy.supplemental import (
    calculate_supplemental_upper_bounds,
    gate_report_path,
    load_supplemental_context,
    read_supplemental_gate,
    supplemental_context_keys,
    write_supplemental_gate,
)
from ecgstudy.utils import sha256_file, utc_timestamp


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
    g4_compute_path = gate_report_path(context, "G4_compute")
    g2_capacity_path = gate_report_path(context, "G2_capacity")
    g3_overfit_path = gate_report_path(context, "G3_overfit")
    g2_capacity_sha256 = sha256_file(g2_capacity_path)
    g3_overfit_sha256 = sha256_file(g3_overfit_path)
    if measured.get("g2_capacity_sha256") != g2_capacity_sha256:
        raise RuntimeError("G4 measurement belongs to a stale G2 capacity report. Remeasure.")
    if measured.get("g3_overfit_sha256") != g3_overfit_sha256:
        raise RuntimeError("G4 measurement belongs to a stale G3 overfit report. Remeasure.")
    hardware = measured.get("hardware", {})
    gpu_name = str(hardware.get("gpu", "")).strip()
    if not gpu_name or gpu_name.upper() == "CPU":
        raise ValueError("G4 approval requires measured CUDA GPU timing.")
    if measured.get("test_records_touched") is not False:
        raise ValueError("G4 compute measurement must not inspect test records.")
    if tuple(measured.get("models", ())) != context["models"]:
        raise ValueError("G4 timing report does not contain the exact registered model set.")
    if measured.get("contexts_by_model") != {
        name: list(supplemental_context_keys(context, name))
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
        "g2_capacity_sha256": g2_capacity_sha256,
        "g3_overfit_sha256": g3_overfit_sha256,
        "g4_compute_report_sha256": sha256_file(g4_compute_path),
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
