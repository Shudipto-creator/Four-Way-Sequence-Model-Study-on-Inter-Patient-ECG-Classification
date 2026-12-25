"""Approve the separate supplemental compute budget after measured G4 review."""
from __future__ import annotations

import argparse
import numpy as np

from ecgstudy.supplemental import (
    load_supplemental_context,
    read_supplemental_gate,
    write_supplemental_gate,
)
from ecgstudy.utils import utc_timestamp


def calculate_supplemental_upper_bounds(report: dict, max_epochs: int, seed_count: int, lr_count: int) -> dict:
    windows = tuple(float(value) for value in report["windows_seconds"])
    models = tuple(report["models"])
    cells = report["window_measurements"]
    estimates = {}
    main_seconds = 0.0
    for model_name in models:
        for window in windows:
            measurement = cells[model_name].get(str(float(window)))
            if not isinstance(measurement, dict) or measurement.get("status") != "completed":
                raise ValueError(f"Missing completed G4 timing for {model_name} at {window:g}s.")
            epoch_seconds = float(measurement.get("epoch_time_s", 0.0))
            if not np.isfinite(epoch_seconds) or epoch_seconds <= 0:
                raise ValueError(f"Invalid G4 epoch time for {model_name} at {window:g}s.")
            peak_memory = measurement.get("peak_allocated_mb")
            if peak_memory is None or not np.isfinite(float(peak_memory)) or float(peak_memory) <= 0:
                raise ValueError(f"Missing GPU memory measurement for {model_name} at {window:g}s.")
            cell_seconds = epoch_seconds * int(max_epochs) * int(seed_count)
            estimates[f"{model_name}_{window:g}s"] = cell_seconds
            main_seconds += cell_seconds

    selection_window = report.get("learning_rate_selection_window_seconds", 3.0)
    selection_seconds = 0.0
    for model_name in models:
        measurement = cells[model_name].get(str(float(selection_window)))
        if measurement is None:
            raise ValueError(
                f"Missing learning rate selection timing window {selection_window:g}s for {model_name}."
            )
        selection_seconds += float(measurement["epoch_time_s"]) * max_epochs * lr_count
    return {
        "main_matrix_seconds_upper_bound": main_seconds,
        "main_matrix_hours_upper_bound": main_seconds / 3600.0,
        "learning_rate_selection_seconds_upper_bound": selection_seconds,
        "learning_rate_selection_hours_upper_bound": selection_seconds / 3600.0,
        "per_model_window_seconds": estimates,
        "seed_count": int(seed_count),
        "maximum_epochs_assumed": int(max_epochs),
        "not_included": [
            "G2 capacity inventory and G3 single batch overfit",
            "RR feature preparation",
            "inference latency and FLOP profiling",
            "statistical analysis and figure generation",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    reason = args.reason.strip()
    if len(reason) < 30:
        raise ValueError("Provide a concrete measured budget review reason of at least 30 characters.")

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity")
    read_supplemental_gate(context, "G3_overfit")
    report = read_supplemental_gate(
        context, "G4_compute", expected_status="measured_not_approved"
    )
    base_training = context["base_config"]["training"]
    bounds = calculate_supplemental_upper_bounds(
        report,
        max_epochs=int(base_training["max_epochs"]),
        seed_count=len(context["seeds"]),
        lr_count=len(context["learning_rate_grid"]),
    )
    report.update({
        "status": "approved_after_measured_budget_review",
        "approved_at_utc": utc_timestamp(),
        "approval_reason": reason,
        "upper_bounds": bounds,
        "approval_scope": "supplemental CNN and RR controls only, not the primary model matrix",
    })
    path = write_supplemental_gate(context, "G4_approval", report)
    print({
        "status": report["status"],
        "gate": str(path),
        "main_matrix_hours_upper_bound": bounds["main_matrix_hours_upper_bound"],
        "learning_rate_selection_hours_upper_bound": bounds[
            "learning_rate_selection_hours_upper_bound"
        ],
        "approval_reason": reason,
    })


if __name__ == "__main__":
    main()
