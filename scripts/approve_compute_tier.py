"""Approve a compute tier only after current, complete G4 measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgstudy.utils import (
    get_git_commit,
    load_yaml,
    sha256_file,
    utc_timestamp,
)


TIER_WINDOWS = {
    "A": (0.8, 3.0, 6.0, 12.0),
    "B": (0.8, 3.0, 12.0),
    "C": (0.8, 6.0),
}
MODEL_NAMES = {"bilstm", "transformer", "mamba", "hybrid"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["A", "B", "C"], required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--report", default="results/gates/G4_compute_budget.json")
    args = parser.parse_args()

    reason = args.reason.strip()
    if len(reason) < 30:
        raise ValueError(
            "Give a concrete measured budget rationale of at least 30 characters."
        )
    config = load_yaml(args.config)
    commit = get_git_commit()
    config_hash = sha256_file(args.config)

    report_path = Path(args.report)
    if not report_path.is_file():
        raise FileNotFoundError("Run scripts/measure_baseline.py before approving a tier.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("git_commit") != commit:
        raise ValueError("G4 report belongs to a different source revision. Rerun G4.")
    if report.get("config_sha256") != config_hash:
        raise ValueError("G4 report belongs to a different configuration. Rerun G4.")

    models = report.get("models", {})
    if set(models) != MODEL_NAMES:
        raise ValueError("G4 must contain 3 second baseline timing for all four models.")
    for name, measurement in models.items():
        if measurement.get("status") != "completed":
            raise ValueError(f"The registered 3 second G4 timing did not complete for {name}.")
        if not measurement.get("epoch_time_s") or float(measurement["epoch_time_s"]) <= 0:
            raise ValueError(f"G4 is missing a valid epoch timing for {name}.")
        if measurement.get("peak_allocated_mb") is None:
            raise ValueError(f"G4 is missing peak GPU memory for {name}.")

    window_measurements = report.get("window_measurements", {})
    missing_models = MODEL_NAMES - set(window_measurements)
    if missing_models:
        raise ValueError(
            f"G4 lacks per-window measurements for: {sorted(missing_models)}"
        )
    selected_windows = TIER_WINDOWS[args.tier]
    failures = []
    for model_name in sorted(MODEL_NAMES):
        model_rows = window_measurements[model_name]
        for window in selected_windows:
            key = str(float(window))
            measurement = model_rows.get(key)
            if measurement is None:
                failures.append(f"{model_name} at {window:g}s is missing")
                continue
            if measurement.get("status") != "completed":
                failures.append(
                    f"{model_name} at {window:g}s status={measurement.get('status')}"
                )
                continue
            if not measurement.get("epoch_time_s") or float(measurement["epoch_time_s"]) <= 0:
                failures.append(f"{model_name} at {window:g}s has no valid epoch time")
            if measurement.get("peak_allocated_mb") is None:
                failures.append(f"{model_name} at {window:g}s has no GPU memory reading")
    if failures:
        raise ValueError(
            f"Tier {args.tier} cannot be approved because required G4 cells are incomplete:\n"
            + "\n".join(failures)
        )

    max_epochs = int(config["training"]["max_epochs"])
    seeds = 5 if args.tier == "A" else 3
    main_seconds = 0.0
    cell_estimates = {}
    for model_name in sorted(MODEL_NAMES):
        for window in selected_windows:
            measurement = window_measurements[model_name][str(float(window))]
            seconds = float(measurement["epoch_time_s"]) * max_epochs * seeds
            main_seconds += seconds
            cell_estimates[f"{model_name}_{window:g}s"] = seconds

    lr_grid = config["training"]["learning_rate_grid"]
    three_second_lr_seconds = sum(
        float(models[name]["epoch_time_s"]) * max_epochs * len(lr_grid)
        for name in MODEL_NAMES
    )
    report["tier_estimate"] = {
        "tier": args.tier,
        "selected_windows_seconds": list(selected_windows),
        "seed_count": seeds,
        "maximum_epochs_assumed": max_epochs,
        "mitbih_main_matrix_seconds_upper_bound": main_seconds,
        "mitbih_main_matrix_hours_upper_bound": main_seconds / 3600.0,
        "learning_rate_selection_seconds_upper_bound": three_second_lr_seconds,
        "learning_rate_selection_hours_upper_bound": three_second_lr_seconds / 3600.0,
        "per_model_window_seconds": cell_estimates,
        "not_included": [
            "PTB-XL training, because separate 10 second timings are not part of G4.",
            "G3 overfit gate, synthetic probe, interpretability, inference profiling, and figure generation.",
        ],
        "assumption": (
            "Uses the measured full epoch time, including validation, multiplied by "
            "the configured maximum epoch count. This is a conservative upper bound "
            "for the MIT-BIH matrix, not a completion time promise."
        ),
    }
    report["approved_tier"] = args.tier
    report["approval_reason"] = reason
    report["approved_at_utc"] = utc_timestamp()
    report["status"] = "approved_after_measured_budget_review"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "approved_tier": args.tier,
        "required_windows": selected_windows,
        "mitbih_upper_bound_hours": report["tier_estimate"][
            "mitbih_main_matrix_hours_upper_bound"
        ],
        "learning_rate_upper_bound_hours": report["tier_estimate"][
            "learning_rate_selection_hours_upper_bound"
        ],
        "not_included": report["tier_estimate"]["not_included"],
        "approval_reason": reason,
    }, indent=2))


if __name__ == "__main__":
    main()
