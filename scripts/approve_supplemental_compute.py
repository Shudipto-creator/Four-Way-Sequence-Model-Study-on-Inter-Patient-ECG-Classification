"""Approve the separate supplemental compute budget after measured G4 review."""
from __future__ import annotations

import argparse
import numpy as np

from ecgstudy.supplemental import (
    load_supplemental_context,
    supplemental_context_keys,
    supplemental_reference_window,
    read_supplemental_gate,
    write_supplemental_gate,
)
from ecgstudy.utils import utc_timestamp


def calculate_supplemental_upper_bounds(report: dict, max_epochs: int, seed_count: int, lr_count: int) -> dict:
    models = tuple(report["models"])
    cells = report["window_measurements"]
    contexts_by_model = report.get("contexts_by_model", {})
    selection_keys = report.get("learning_rate_selection_key_by_model", {})
    if set(contexts_by_model) != set(models) or set(selection_keys) != set(models):
        raise ValueError("G4 report lacks per model context keys or learning rate timing keys.")
    estimates = {}
    main_seconds = 0.0
    for model_name in models:
        context_keys = tuple(contexts_by_model[model_name])
        if not context_keys:
            raise ValueError(f"G4 has no measured contexts for {model_name}.")
        if set(cells.get(model_name, {})) != set(context_keys):
            raise ValueError(f"G4 measured context cells do not match the registered contexts for {model_name}.")
        for context_key in context_keys:
            measurement = cells[model_name].get(context_key)
            if not isinstance(measurement, dict) or measurement.get("status") != "completed":
                raise ValueError(f"Missing completed G4 timing for {model_name} at {context_key}.")
            epoch_seconds = float(measurement.get("epoch_time_s", 0.0))
            if not np.isfinite(epoch_seconds) or epoch_seconds <= 0:
                raise ValueError(f"Invalid G4 epoch time for {model_name} at {context_key}.")
            peak_memory = measurement.get("peak_allocated_mb")
            if peak_memory is None or not np.isfinite(float(peak_memory)) or float(peak_memory) <= 0:
                raise ValueError(f"Missing GPU memory measurement for {model_name} at {context_key}.")
            cell_seconds = epoch_seconds * int(max_epochs) * int(seed_count)
            estimates[f"{model_name}_{context_key}"] = cell_seconds
            main_seconds += cell_seconds

    selection_seconds = 0.0
    for model_name in models:
        selection_key = str(selection_keys[model_name])
        measurement = cells[model_name].get(selection_key)
        if not isinstance(measurement, dict) or measurement.get("status") != "completed":
            raise ValueError(
                f"Missing learning rate selection timing cell {selection_key} for {model_name}."
            )
        selection_seconds += float(measurement["epoch_time_s"]) * max_epochs * lr_count
    return {
        "main_matrix_seconds_upper_bound": main_seconds,
        "main_matrix_hours_upper_bound": main_seconds / 3600.0,
        "learning_rate_selection_seconds_upper_bound": selection_seconds,
        "learning_rate_selection_hours_upper_bound": selection_seconds / 3600.0,
        "per_model_window_seconds": estimates,
        "unique_fitted_condition_count": len(estimates),
        "context_independent_models": report.get("context_independent_models", []),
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
    g2_report = read_supplemental_gate(context, "G2_capacity")
    read_supplemental_gate(context, "G3_overfit")
    report = read_supplemental_gate(
        context, "G4_compute", expected_status="measured_not_approved"
    )
    expected_contexts = {
        name: list(supplemental_context_keys(context, name))
        for name in context["models"]
    }
    expected_loader_windows = {
        name: {
            key: supplemental_reference_window(context, name, key)
            for key in expected_contexts[name]
        }
        for name in context["models"]
    }
    expected_selection_keys = {
        name: (
            "context_independent"
            if name in context["context_independent_models"]
            else format(
                float(context["supplemental_config"]["learning_rate_selection_window_seconds"]),
                "g",
            )
        )
        for name in context["models"]
    }
    if report.get("contexts_by_model") != expected_contexts:
        raise RuntimeError("G4 report context map does not match the approved supplemental config.")
    if report.get("loader_windows_by_model") != expected_loader_windows:
        raise RuntimeError("G4 report loader reference windows do not match the approved config.")
    if report.get("learning_rate_selection_key_by_model") != expected_selection_keys:
        raise RuntimeError("G4 learning rate timing keys do not match the approved model contexts.")
    if report.get("parameter_inventory") != g2_report.get("models"):
        raise RuntimeError("G4 parameter inventory does not match the supplemental G2 gate.")
    if g2_report.get("contexts_by_model") != expected_contexts:
        raise RuntimeError("Supplemental G2 context map does not match the current config.")
    if g2_report.get("unique_fitted_condition_count") != sum(
        len(values) for values in expected_contexts.values()
    ):
        raise RuntimeError("Supplemental G2 fitted condition count is invalid.")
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
