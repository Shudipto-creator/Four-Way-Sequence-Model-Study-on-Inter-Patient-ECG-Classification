"""Recreate test metrics and prediction files from a saved MIT-BIH checkpoint."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.evaluate import evaluate_classifier, save_predictions
from ecgstudy.models.factory import build_model
from ecgstudy.utils import load_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True)
    parser.add_argument("--window", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    config = load_yaml(args.config)
    data = config["data"]["mitbih"]
    protocol = config.get("protocol", "strict_subject")
    split = resolve_mitbih_splits(protocol, load_validation_records(data["validation_records_file"]))
    index = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    dataset = MITBIHWindowDataset(index, Path(config["paths"]["processed_data"]) / "signals",
                                  "test", args.window, int(data["sampling_rate"]))
    loader = DataLoader(dataset, batch_size=int(config["training"]["micro_batch_size"]), shuffle=False)
    model = build_model(args.model, config, variant=args.variant)
    run_id = f"mitbih_{args.model}_{args.window:g}s_seed{args.seed}_{protocol}_{args.variant}"
    checkpoint = Path(args.checkpoint or Path(config["paths"]["checkpoints"]) / f"{run_id}.pt")
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    metrics, predictions = evaluate_classifier(model, loader)
    out = Path(config["paths"]["results"])
    save_predictions(out / "preds" / f"{run_id}_reproduced.npz", predictions)
    print(json.dumps({
        "run_id": run_id, "best_epoch": payload.get("best_epoch"),
        "best_validation_macro_f1": payload.get("best_val_macro_f1"),
        "test_metrics": {k: v for k, v in metrics.items() if k != "confusion_matrix"},
    }, indent=2, default=str))

if __name__ == "__main__":
    main()
