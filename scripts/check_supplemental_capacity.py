"""Build a separate capacity inventory for supplemental ECG controls."""
from __future__ import annotations

import argparse

from ecgstudy.supplemental import (
    load_supplemental_context,
    supplemental_context_keys,
    supplemental_capacity_inventory,
    write_supplemental_gate,
)
from ecgstudy.utils import get_hardware_info, utc_timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    inventory = supplemental_capacity_inventory(context)
    expected = set(context["models"])
    if set(inventory) != expected:
        raise RuntimeError("Supplemental capacity inventory does not cover the exact model set.")
    for name, row in inventory.items():
        if row["num_classes"] != 4 or row["trainable_parameters"] <= 0:
            raise RuntimeError(f"Invalid four class capacity report for {name}.")
    report = {
        "status": "PASS",
        "timestamp": utc_timestamp(),
        "models": inventory,
        "windows_seconds": list(context["windows_seconds"]),
        "contexts_by_model": {
            name: list(supplemental_context_keys(context, name))
            for name in context["models"]
        },
        "unique_fitted_condition_count": sum(
            len(supplemental_context_keys(context, name))
            for name in context["models"]
        ),
        "context_independent_models": list(context["context_independent_models"]),
        "seeds": list(context["seeds"]),
        "protocol": context["protocol"],
        "primary_classes": list(context["primary_classes"]),
        "parameter_matching_claim": False,
        "note": (
            "Supplemental capacity is reported separately. These architectures are not "
            "required to match one another or the four registered sequence models."
        ),
        "hardware_at_inventory": get_hardware_info(),
    }
    path = write_supplemental_gate(context, "G2_capacity", report)
    print({"status": report["status"], "gate": str(path), "models": inventory})


if __name__ == "__main__":
    main()
