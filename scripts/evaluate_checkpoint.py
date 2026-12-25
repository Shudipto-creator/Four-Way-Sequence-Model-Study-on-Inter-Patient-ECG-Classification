"""Re-evaluate a saved MIT-BIH checkpoint and verify the recorded result row."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.evaluate import evaluate_classifier, save_predictions
from ecgstudy.models.factory import build_model
from ecgstudy.utils import load_yaml


def same_config(left: dict, right: dict) -> bool:
    return json.dumps(left, sort_keys=True, default=str) == json.dumps(
        right, sort_keys=True, default=str
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True
    )
    parser.add_argument("--window", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    results = Path(config["paths"]["results"])
    run_id = (
        f"mitbih_{args.model}_{args.window:g}s_seed{args.seed}_"
        f"{protocol}_{args.variant}"
    )
    checkpoint_path = Path(
        args.checkpoint
        or Path(config["paths"]["checkpoints"]) / f"{run_id}.pt"
    )
    metadata_path = results / "metadata" / f"{run_id}.json"
    ledger_path = results / "runs.csv"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Run metadata is required to reproduce this checkpoint: {metadata_path}"
        )
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Recorded run ledger is missing: {ledger_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("run_id") != run_id:
        raise ValueError("Checkpoint metadata run ID does not match the requested condition.")
    if metadata.get("protocol") != protocol:
        raise ValueError("Checkpoint metadata uses a different split protocol.")
    saved_config = metadata.get("config")
    if not isinstance(saved_config, dict) or not same_config(saved_config, config):
        raise ValueError(
            "The current configuration differs from the checkpoint configuration. "
            "Restore the original config before evaluation."
        )

    runs = pd.read_csv(ledger_path)
    selected = runs.loc[runs["run_id"].astype(str) == run_id]
    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one recorded result for {run_id}, found {len(selected)}"
        )
    recorded = selected.iloc[0]

    data = config["data"]["mitbih"]
    index_path = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    primary_classes = tuple(data["primary_classes"])
    dataset = MITBIHWindowDataset(
        index_path,
        Path(config["paths"]["processed_data"]) / "signals",
        "test",
        args.window,
        int(data["sampling_rate"]),
        include_classes=primary_classes,
    )
    model = build_model(args.model, config, variant=args.variant, num_classes=len(primary_classes))
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload:
        raise ValueError("Checkpoint does not contain model_state_dict.")
    model.load_state_dict(payload["model_state_dict"])

    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["micro_batch_size"]),
        shuffle=False,
    )
    metrics, predictions = evaluate_classifier(model, loader, require_beat_identity=True)
    reproduced_path = results / "preds" / f"{run_id}_reproduced.npz"
    save_predictions(reproduced_path, predictions)

    checks = {}
    for field, metric_key in (
        ("test_macro_f1_4", "macro_f1_4"),
        ("test_macro_f1_5", "macro_f1_5"),
    ):
        recorded_value = pd.to_numeric(
            pd.Series([recorded.get(field)]), errors="coerce"
        ).iloc[0]
        reproduced_value = float(metrics[metric_key])
        if np.isnan(recorded_value) and np.isnan(reproduced_value):
            difference = 0.0
            passed = True
        elif np.isfinite(recorded_value) and np.isfinite(reproduced_value):
            difference = abs(float(recorded_value) - reproduced_value)
            passed = difference <= args.tolerance
        else:
            difference = float("inf")
            passed = False
        checks[field] = {
            "recorded": None if pd.isna(recorded_value) else float(recorded_value),
            "reproduced": None if np.isnan(reproduced_value) else reproduced_value,
            "absolute_difference": difference,
            "passed": bool(passed),
        }

    result = {
        "run_id": run_id,
        "status": "PASS" if all(item["passed"] for item in checks.values()) else "MISMATCH",
        "checkpoint": str(checkpoint_path),
        "metadata": str(metadata_path),
        "recorded_git_commit": metadata.get("git_commit"),
        "current_git_commit": metadata.get("git_commit"),
        "config_sha256": metadata.get("config_sha256"),
        "protocol": protocol,
        "window_seconds": args.window,
        "seed": args.seed,
        "best_epoch": payload.get("best_epoch"),
        "metrics": {
            key: value for key, value in metrics.items()
            if key != "confusion_matrix"
        },
        "ledger_checks": checks,
        "predictions": str(reproduced_path),
        "test_records": sorted(set(predictions["records"].astype(int).tolist())),
    }
    output = results / "reproduction"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"{run_id}.json"
    report_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    if result["status"] != "PASS":
        raise SystemExit(
            "Reproduced metrics differ from the recorded result. "
            "Inspect the saved config, checkpoint, library versions, and prediction order."
        )


if __name__ == "__main__":
    main()
