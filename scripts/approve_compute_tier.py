"""Record a deliberate experiment-tier choice after reviewing G4 measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgstudy.utils import utc_timestamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["A", "B", "C"], required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--report", default="results/gates/G4_compute_budget.json")
    args = parser.parse_args()
    reason = args.reason.strip()
    if len(reason) < 20:
        raise ValueError("Give a concrete compute-budget reason of at least 20 characters.")

    report_path = Path(args.report)
    if not report_path.is_file():
        raise FileNotFoundError("Run scripts/measure_baseline.py before approving a tier.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    required = {"bilstm", "transformer", "mamba", "hybrid"}
    if set(report.get("models", {})) != required:
        raise ValueError("G4 must contain measured timings for all four model families.")
    for name, record in report["models"].items():
        if not record.get("epoch_time_s") or float(record["epoch_time_s"]) <= 0:
            raise ValueError(f"G4 is missing a valid epoch timing for {name}.")
        if record.get("peak_allocated_mb") is None:
            raise ValueError(f"G4 is missing peak GPU memory for {name}.")
    report["approved_tier"] = args.tier
    report["approval_reason"] = reason
    report["approved_at_utc"] = utc_timestamp()
    report["status"] = "approved_after_measured_budget_review"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Tier {args.tier} recorded in {report_path}")


if __name__ == "__main__":
    main()
