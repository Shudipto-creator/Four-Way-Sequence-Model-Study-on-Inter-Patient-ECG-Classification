"""Run the G3 tiny-set overfit gate on development records only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Subset

from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.models.factory import build_model, count_parameters
from ecgstudy.utils import get_git_commit, get_hardware_info, load_yaml, set_seed, utc_timestamp


def balanced_subset(labels: np.ndarray, per_class: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    selected = []
    absent = []
    for class_id in sorted(np.unique(labels).tolist()):
        candidates = np.flatnonzero(labels == class_id)
        if len(candidates) < per_class:
            absent.append((int(class_id), int(len(candidates))))
            continue
        selected.extend(rng.choice(candidates, size=per_class, replace=False).tolist())
    if absent:
        raise RuntimeError(
            f"Insufficient examples for a balanced overfit subset: {absent}. "
            "Do not silently reduce the declared sample count."
        )
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--models", nargs="+", default=["bilstm", "transformer", "mamba", "hybrid"]
    )
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--per-class", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()

    config = load_yaml(args.config)
    data_cfg = config["data"]["mitbih"]
    protocol = config.get("protocol", "strict_subject")
    split = resolve_mitbih_splits(
        protocol, load_validation_records(data_cfg["validation_records_file"])
    )
    index = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    signals = Path(config["paths"]["processed_data"]) / "signals"
    full_dataset = MITBIHWindowDataset(
        index, signals, "train", args.window, int(data_cfg["sampling_rate"])
    )
    indices = balanced_subset(full_dataset.labels, args.per_class, args.seed)
    dataset = Subset(full_dataset, indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "gate": "G3",
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "protocol": protocol,
        "train_records_only": list(split.train_records),
        "validation_records_touched": False,
        "test_records_touched": False,
        "seed": args.seed,
        "window_seconds": args.window,
        "examples_per_class": args.per_class,
        "sample_count": len(dataset),
        "device": get_hardware_info(),
        "models": {},
    }

    for name in args.models:
        set_seed(args.seed)
        model = build_model(name, config)
        if (
            name in {"mamba", "hybrid"}
            and model.mamba_impl == "fallback"
            and not bool(config["model"].get("allow_slow_fallback_training", False))
        ):
            raise RuntimeError(
                f"{name} resolved to the pure-PyTorch fallback. Install the official "
                "CUDA selective-scan kernel before running the full G3 gate."
            )
        model = model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.0
        )
        criterion = torch.nn.CrossEntropyLoss()
        history = []
        best_accuracy = 0.0
        stable_success_epochs = 0
        start = time.perf_counter()

        for epoch in range(args.epochs):
            model.train()
            total_loss, count = 0.0, 0
            for x, y, _metadata in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(y)
                count += len(y)

            model.eval()
            truth, predictions = [], []
            with torch.inference_mode():
                for x, y, _metadata in DataLoader(
                    dataset, batch_size=args.batch_size, shuffle=False
                ):
                    logits = model(x.to(device))
                    truth.extend(y.numpy().tolist())
                    predictions.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
            accuracy = float(accuracy_score(truth, predictions))
            best_accuracy = max(best_accuracy, accuracy)
            history.append({
                "epoch": epoch + 1,
                "mean_train_loss": total_loss / max(count, 1),
                "train_accuracy": accuracy,
            })
            if accuracy >= 0.98:
                stable_success_epochs += 1
            else:
                stable_success_epochs = 0
            if stable_success_epochs >= 3:
                break

        duration = time.perf_counter() - start
        status = "PASS" if stable_success_epochs >= 3 else "FAIL"
        model_result = {
            "status": status,
            "model": model.model_name,
            "parameters": count_parameters(model),
            "epochs_run": len(history),
            "best_train_accuracy": best_accuracy,
            "final_train_accuracy": history[-1]["train_accuracy"],
            "final_train_loss": history[-1]["mean_train_loss"],
            "elapsed_seconds": duration,
            "history": history,
        }
        report["models"][name] = model_result
        print(name, status, f"accuracy={best_accuracy:.4f}", f"seconds={duration:.1f}")

    report["status"] = (
        "PASS" if all(item["status"] == "PASS" for item in report["models"].values())
        else "FAIL"
    )
    target = Path(config["paths"]["results"]) / "gates" / "G3_single_batch_overfit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, indent=2))
    if report["status"] != "PASS":
        raise SystemExit("G3 failed. Fix the model or training path before baseline runs.")


if __name__ == "__main__":
    main()
