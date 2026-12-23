"""Run the G3 single-batch overfit gate using development records only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.data.labels import AAMI_CLASSES, AAMI_MACRO_CLASSES
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.models.factory import build_model, count_parameters
from ecgstudy.utils import (
    get_git_commit, get_hardware_info, load_yaml, set_seed, sha256_file,
    utc_timestamp,
)


def balanced_subset(
    labels: np.ndarray, total_samples: int = 64, seed: int = 71,
) -> tuple[list[int], dict[str, int]]:
    """Choose unique training examples balanced over the registered primary metric classes.

    MIT-BIH retains five AAMI output labels, but the registered primary macro-F1
    metric is defined over N, S, V, and F. Q remains in the complete dataset and
    in the model's five-logit output. It is not duplicated to manufacture a
    balanced G3 batch when its training support is too small.
    """
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"G3 labels must be one-dimensional, got shape {labels.shape}.")
    if total_samples < len(AAMI_MACRO_CLASSES):
        raise ValueError(
            f"G3 needs at least {len(AAMI_MACRO_CLASSES)} examples to represent "
            "every primary metric class."
        )
    valid_ids = set(range(len(AAMI_CLASSES)))
    found_ids = set(np.unique(labels).tolist())
    unexpected = found_ids - valid_ids
    if unexpected:
        raise ValueError(f"Training labels contain unknown AAMI class IDs: {sorted(unexpected)}")

    primary_ids = [AAMI_CLASSES.index(name) for name in AAMI_MACRO_CLASSES]
    base, remainder = divmod(total_samples, len(primary_ids))
    requested = {
        class_name: base + (1 if position < remainder else 0)
        for position, class_name in enumerate(AAMI_MACRO_CLASSES)
    }

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for class_name, class_id in zip(AAMI_MACRO_CLASSES, primary_ids, strict=True):
        required = requested[class_name]
        candidates = np.flatnonzero(labels == class_id)
        if len(candidates) < required:
            raise RuntimeError(
                f"Primary AAMI class {class_name} has {len(candidates)} training "
                f"examples, but the G3 subset requires {required}. Do not duplicate "
                "beats or alter the patient split. Inspect G1 class support and "
                "document a protocol amendment if a primary class is insufficient."
            )
        selected.extend(
            rng.choice(candidates, size=required, replace=False).astype(int).tolist()
        )

    rng.shuffle(selected)
    if len(selected) != total_samples or len(set(selected)) != total_samples:
        raise AssertionError("G3 sampler did not return the requested number of unique examples.")
    return selected, requested


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--models", nargs="+", default=["bilstm", "transformer", "mamba", "hybrid"]
    )
    parser.add_argument("--window", type=float, default=3.0)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()

    required_models = {"bilstm", "transformer", "mamba", "hybrid"}
    if set(args.models) != required_models or len(args.models) != len(required_models):
        raise ValueError(
            "G3 must run exactly the four registered model families: "
            "bilstm, transformer, mamba, hybrid."
        )
    if args.epochs < 3:
        raise ValueError("G3 needs at least three epochs to verify consecutive-epoch success.")

    config = load_yaml(args.config)
    results_root = Path(config["paths"]["results"])
    expected_commit = get_git_commit()
    expected_config_hash = sha256_file(args.config)
    g1_path = results_root / "gates" / "G1_data_approval.json"
    g2_path = results_root / "metadata" / "parameter_match.json"
    for gate_path in (g1_path, g2_path):
        if not gate_path.is_file():
            raise FileNotFoundError(
                f"Required prior gate evidence is missing: {gate_path}"
            )
    g1 = json.loads(g1_path.read_text(encoding="utf-8"))
    g2 = json.loads(g2_path.read_text(encoding="utf-8"))
    if g1.get("status") != "approved_after_data_review":
        raise RuntimeError("G1 data review has not been explicitly approved.")
    if g2.get("status") != "PASS":
        raise RuntimeError("G2 parameter matching has not passed.")
    for name, report in (("G1", g1), ("G2", g2)):
        if report.get("git_commit") != expected_commit:
            raise RuntimeError(f"{name} evidence belongs to another source revision.")
        if report.get("config_sha256") != expected_config_hash:
            raise RuntimeError(f"{name} evidence belongs to another configuration.")

    data_cfg = config["data"]["mitbih"]
    protocol = config.get("protocol", "strict_subject")
    split = resolve_mitbih_splits(
        protocol, load_validation_records(data_cfg["validation_records_file"])
    )
    processed = Path(config["paths"]["processed_data"])
    index_path = processed / f"mitbih_index_{protocol}.csv"
    signal_dir = processed / "signals"
    full_dataset = MITBIHWindowDataset(
        index_path, signal_dir, "train", args.window, int(data_cfg["sampling_rate"])
    )

    full_training_support = {
        class_name: int(np.count_nonzero(full_dataset.labels == class_id))
        for class_id, class_name in enumerate(AAMI_CLASSES)
    }
    indices, class_counts = balanced_subset(
        full_dataset.labels, total_samples=args.samples, seed=args.seed
    )
    dataset = Subset(full_dataset, indices)
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    x_batch, y_batch, _metadata = next(iter(loader))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)

    q_support = full_training_support.get("Q", 0)
    report = {
        "gate": "G3",
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "config_sha256": expected_config_hash,
        "g1_approval": str(g1_path),
        "g2_parameter_match": str(g2_path),
        "protocol": protocol,
        "train_records_only": list(split.train_records),
        "validation_records_touched": False,
        "test_records_touched": False,
        "seed": args.seed,
        "window_seconds": args.window,
        "sample_count": len(dataset),
        "sampling_policy": "balanced_primary_metric_classes_without_replacement",
        "g3_sampling_classes": list(AAMI_MACRO_CLASSES),
        "class_counts": class_counts,
        "available_training_class_support": full_training_support,
        "Q_class_handling": {
            "training_support": q_support,
            "selected_for_g3": 0,
            "reason": (
                "Q is retained as the fifth model output and remains in the full "
                "training and evaluation data. G3's fixed 64-example engineering "
                "gate is balanced over the registered primary metric classes "
                "N, S, V, and F. Q is not duplicated to force a five-class balance."
            ),
        },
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
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        criterion = torch.nn.CrossEntropyLoss()
        history = []
        best_accuracy = 0.0
        stable_success_epochs = 0
        start = time.perf_counter()

        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            model.eval()
            with torch.inference_mode():
                predictions = model(x_batch).argmax(dim=-1)
                accuracy = float((predictions == y_batch).float().mean().item())
            best_accuracy = max(best_accuracy, accuracy)
            history.append({
                "epoch": epoch + 1,
                "train_loss": float(loss.item()),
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
        report["models"][name] = {
            "status": status,
            "model": model.model_name,
            "parameters": count_parameters(model),
            "epochs_run": len(history),
            "best_train_accuracy": best_accuracy,
            "final_train_accuracy": history[-1]["train_accuracy"],
            "final_train_loss": history[-1]["train_loss"],
            "elapsed_seconds": duration,
            "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
            "history": history,
        }
        print(name, status, f"accuracy={best_accuracy:.4f}", f"seconds={duration:.1f}")

    report["status"] = (
        "PASS" if all(item["status"] == "PASS" for item in report["models"].values())
        else "FAIL"
    )
    target = Path(config["paths"]["results"]) / "gates" / "G3_single_batch_overfit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "sample_count": report["sample_count"],
        "sampling_policy": report["sampling_policy"],
        "class_counts": report["class_counts"],
        "available_training_class_support": report["available_training_class_support"],
    }, indent=2))
    if report["status"] != "PASS":
        raise SystemExit("G3 failed. Fix the model or training path before baseline runs.")


if __name__ == "__main__":
    main()
