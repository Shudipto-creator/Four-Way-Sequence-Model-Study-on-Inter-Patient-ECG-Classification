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
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.models.factory import build_model, count_parameters
from ecgstudy.utils import (
    get_git_commit, get_hardware_info, load_yaml, set_seed, sha256_file,
    utc_timestamp,
)


REGISTERED_MODELS = ("bilstm", "transformer", "mamba", "hybrid")


def validate_g3_request(
    models: list[str] | tuple[str, ...],
    epochs: int,
    samples: int,
    num_classes: int,
) -> None:
    """Reject partial model gates and underspecified consecutive epoch checks."""
    if len(models) != len(REGISTERED_MODELS) or set(models) != set(REGISTERED_MODELS):
        raise ValueError(
            "G3 must run exactly the four registered model families: "
            + ", ".join(REGISTERED_MODELS)
        )
    if epochs < 3:
        raise ValueError("G3 needs at least three epochs to check consecutive-epoch success.")
    if samples != 64:
        raise ValueError("The registered G3 engineering gate requires exactly 64 unique samples.")
    if num_classes != 4:
        raise ValueError("The registered MIT-BIH G3 gate requires four primary classes.")


def balanced_subset(
    labels: np.ndarray, total_samples: int = 64, seed: int = 71,
    num_classes: int = 4,
) -> tuple[list[int], dict[int, int]]:
    """Select a nearly balanced subset without replacement from task classes only."""
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("G3 labels must be a non-empty one-dimensional array.")
    unexpected = set(np.unique(labels).tolist()) - set(range(num_classes))
    if unexpected:
        raise ValueError(
            f"G3 labels contain classes outside the configured primary task: {sorted(unexpected)}"
        )
    if num_classes < 2 or total_samples < num_classes:
        raise ValueError("The overfit subset must cover every configured task class.")
    base, remainder = divmod(total_samples, num_classes)
    requested = {
        class_id: base + (1 if class_id < remainder else 0)
        for class_id in range(num_classes)
    }
    rng = np.random.default_rng(seed)
    selected = []
    for class_id, count in requested.items():
        candidates = np.flatnonzero(labels == class_id)
        if len(candidates) < count:
            raise RuntimeError(
                f"AAMI class {class_id} has {len(candidates)} training examples, "
                f"but the G3 subset requires {count}. Stop and inspect G1 class support."
            )
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    rng.shuffle(selected)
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
    validate_g3_request(args.models, args.epochs, args.samples, 4)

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
    import json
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
    primary_classes = tuple(data_cfg["primary_classes"])
    if primary_classes != ("N", "S", "V", "F"):
        raise ValueError("G3 requires the registered N/S/V/F primary task.")
    manifest_path = processed / f"manifest_{protocol}.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"G1 preprocessing manifest is missing: {manifest_path}")
    if g1.get("protocol") != protocol:
        raise RuntimeError("G1 approval uses a different split protocol.")
    if tuple(g1.get("primary_classes", ())) != primary_classes:
        raise RuntimeError("G1 approval uses a different primary class policy.")
    if g1.get("index_sha256") != sha256_file(index_path):
        raise RuntimeError("Processed index changed after G1 approval. Re-review G1.")
    if g1.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("Preprocessing manifest changed after G1 approval. Re-review G1.")
    for split_name in ("train", "validation", "test"):
        split_path = index_path.with_name(
            f"{index_path.stem}_{split_name}{index_path.suffix}"
        )
        if (
            not split_path.is_file()
            or g1.get("split_index_sha256", {}).get(split_name) != sha256_file(split_path)
        ):
            raise RuntimeError(
                f"G1 {split_name} split isolated index is missing or stale."
            )
    if set(g2.get("counts", {})) != set(REGISTERED_MODELS):
        raise RuntimeError("G2 report does not contain all four registered model families.")
    full_dataset = MITBIHWindowDataset(
        index_path, signal_dir, "train", args.window, int(data_cfg["sampling_rate"]),
        include_classes=primary_classes,
    )
    indices, class_counts = balanced_subset(
        full_dataset.labels, total_samples=args.samples, seed=args.seed,
        num_classes=len(primary_classes),
    )
    dataset = Subset(full_dataset, indices)
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    x_batch, y_batch, _metadata = next(iter(loader))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)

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
        "class_counts": {
            class_name: int(class_counts[class_id])
            for class_id, class_name in enumerate(primary_classes)
        },
        "primary_classes": list(primary_classes),
        "sampling_policy": "balanced_primary_classes_without_replacement",
        "available_primary_training_support": {
            class_name: int(np.count_nonzero(full_dataset.labels == class_id))
            for class_id, class_name in enumerate(primary_classes)
        },
        "source_annotation_support_from_g1": g1.get("beat_support_all_aami_annotations", {}).get("Q", {}),
        "excluded_q_patient_support_from_g1": g1.get("independent_patient_support_by_class", {}).get("train", {}).get("Q", 0),
        "device": get_hardware_info(),
        "models": {},
    }

    for name in args.models:
        set_seed(args.seed)
        model = build_model(name, config, num_classes=len(primary_classes))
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
        "class_counts": report["class_counts"],
    }, indent=2))
    if report["status"] != "PASS":
        raise SystemExit("G3 failed. Fix the model or training path before baseline runs.")


if __name__ == "__main__":
    main()
