"""Preflight the complete independent supplemental training matrix."""
from __future__ import annotations

import argparse
import json

from ecgstudy.supplemental import (
    load_supplemental_context,
    read_supplemental_gate,
    validate_supplemental_learning_rate_payload,
    supplemental_context_keys,
    supplemental_reference_window,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    g2 = read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    g3 = read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    g4 = read_supplemental_gate(
        context, "G4_approval",
        expected_status="approved_after_measured_budget_review",
    )
    g5 = read_supplemental_gate(
        context, "G5_learning_rates", expected_status="validation_selected"
    )
    selected = validate_supplemental_learning_rate_payload(context, g5)
    if g5.get("test_records_touched") is not False:
        raise RuntimeError("G5 learning rate selection inspected test records.")
    contexts = {
        name: list(supplemental_context_keys(context, name))
        for name in context["models"]
    }
    loader_windows = {
        name: supplemental_reference_window(
            context,
            name,
            "context_independent" if name in context["context_independent_models"]
            else format(float(context["supplemental_config"]["learning_rate_selection_window_seconds"]), "g"),
        )
        for name in context["models"]
    }
    fitted_conditions = sum(len(value) for value in contexts.values())
    final_runs = fitted_conditions * len(context["seeds"])
    print(json.dumps({
        "status": "ready_for_supplemental_training",
        "source_revision": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "protocol": context["protocol"],
        "primary_classes": list(context["primary_classes"]),
        "models": list(context["models"]),
        "contexts_by_model": contexts,
        "loader_reference_windows_seconds": loader_windows,
        "seeds": list(context["seeds"]),
        "unique_fitted_conditions": fitted_conditions,
        "planned_final_runs": final_runs,
        "selected_learning_rates": selected,
        "gates": {
            "G2_capacity": g2["status"],
            "G3_overfit": g3["status"],
            "G4_approval": g4["status"],
            "G5_learning_rates": g5["status"],
        },
        "rr_oracle": "annotation assisted, offline, non causal; not deployable real time input",
        "parameter_matching_claim": False,
        "test_records_touched": False,
    }, indent=2))


if __name__ == "__main__":
    main()
