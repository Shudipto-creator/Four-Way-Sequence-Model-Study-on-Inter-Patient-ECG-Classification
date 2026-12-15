"""Train and evaluate a mixed-distance synthetic exact-recall probe."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import torch
from torch.utils.data import ConcatDataset, DataLoader
from ecgstudy.data.probe import RecallProbeDataset
from ecgstudy.models.factory import build_model
from ecgstudy.probe import evaluate_probe, bootstrap_accuracy_interval
from ecgstudy.utils import (
    PROBE_COLUMNS, append_csv_row, get_git_commit, get_hardware_info,
    init_result_ledgers, load_yaml, set_seed, sha256_file,
    utc_timestamp, write_json_atomic,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--examples-per-key", type=int, default=64)
    parser.add_argument("--train-distances", nargs="+", type=int, default=[2, 8, 32, 128, 512])
    parser.add_argument("--test-distances", nargs="+", type=int, default=[2, 8, 32, 128, 512, 1024])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=["full", "local_only", "summary_only", "no_gate", "mamba_only", "attention_only"], default="full")
    parser.add_argument("--implementation", choices=["auto", "kernel", "fallback"], default="auto")
    args = parser.parse_args()
    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    index = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    signals = Path(config["paths"]["processed_data"]) / "signals"
    if protocol != "strict_subject":
        raise ValueError("The registered recall probe requires the strict_subject patient split.")
    if not args.train_distances or not args.test_distances:
        raise ValueError("Both train and test distance lists must be non-empty")
    if len(set(args.train_distances)) != len(args.train_distances):
        raise ValueError("Training distances must be unique.")
    if len(set(args.test_distances)) != len(args.test_distances):
        raise ValueError("Test distances must be unique.")
    if any(distance < 1 for distance in args.train_distances + args.test_distances):
        raise ValueError("Probe distances must be positive numbers of beats")
    if args.model != "hybrid" and args.variant != "full":
        raise ValueError("Hybrid variants can only be used with --model hybrid.")
    run_id = f"probe_{args.model}_{args.variant}_seed{args.seed}_{protocol}"
    results_root = Path(config["paths"]["results"])
    ledger_path = results_root / "probe.csv"
    completed_distances = set()
    if ledger_path.is_file():
        with ledger_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("run_id") == run_id:
                    completed_distances.add(int(row["d_beats"]))
    missing_distances = set(args.test_distances) - completed_distances
    if not missing_distances:
        print(f"Skipping completed probe run {run_id}")
        return
    datasets = {
        "train": {
            distance: RecallProbeDataset(
                index, signals, "train", distance, args.examples_per_key, args.seed + distance
            ) for distance in args.train_distances
        },
        "validation": {
            distance: RecallProbeDataset(
                index, signals, "validation", distance, args.examples_per_key,
                args.seed + 10000 + distance
            ) for distance in args.train_distances
        },
        "test": {
            distance: RecallProbeDataset(
                index, signals, "test", distance, args.examples_per_key,
                args.seed + 20000 + distance
            ) for distance in args.test_distances
        },
    }
    subject_sets = {
        split_name: set(dataset.record_to_subject.values())
        for split_name, distance_map in datasets.items()
        for dataset in list(distance_map.values())[:1]
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = subject_sets[left] & subject_sets[right]
        if overlap:
            raise RuntimeError(
                f"Probe patient leakage between {left} and {right}: {sorted(overlap)}"
            )
    train_set = ConcatDataset(list(datasets["train"].values()))
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    val_set = ConcatDataset(list(datasets["validation"].values()))
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    model_config = dict(config)
    model_config["model"] = dict(config["model"])
    model_config["model"]["mamba"] = dict(config["model"]["mamba"])
    model_config["model"]["mamba"]["implementation"] = args.implementation
    # Preserve the registered shared patch size: 288 samples per beat equals 36 tokens.
    model_config["model"]["hybrid"] = dict(config["model"]["hybrid"])
    model_config["model"]["hybrid"]["implementation"] = args.implementation
    set_seed(args.seed)
    model = build_model(
        args.model, model_config, num_classes=2, readout_mode="query", variant=args.variant
    )
    requires_mamba = args.model == "mamba" or (
        args.model == "hybrid" and args.variant != "attention_only"
    )
    if requires_mamba and max(args.test_distances) > 8 and model.mamba_impl == "fallback":
        raise RuntimeError(
            "The long-range Mamba probe requires the official CUDA selective-scan kernel. "
            "The pure-PyTorch fallback is for unit tests and small synthetic checks only."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    best_score, best_state, best_epoch = -1.0, None, 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        for x, y, metadata in train_loader:
            x, y = x.to(device), y.to(device)
            center = metadata["center_sample"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, center_sample=center)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for x, y, metadata in val_loader:
                logits = model(x.to(device), center_sample=metadata["center_sample"].to(device))
                correct += int((logits.argmax(-1).cpu() == y).sum())
                total += len(y)
        score = correct / max(total, 1)
        history.append({"epoch": epoch + 1, "validation_accuracy": score})
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        print(f"epoch={epoch+1} validation_accuracy={score:.4f}")
    if best_state is None:
        raise RuntimeError("Probe training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    checkpoint_path = Path(config["paths"]["checkpoints"]) / f"{run_id}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "best_val_accuracy": best_score,
        "best_epoch": best_epoch,
        "train_distances": list(args.train_distances),
        "test_distances": list(args.test_distances),
        "variant": args.variant,
        "seed": args.seed,
    }, checkpoint_path)
    rows = []
    for distance, dataset in datasets["test"].items():
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        result = evaluate_probe(model, loader, device)
        low, high = bootstrap_accuracy_interval(
            result["y_true"], result["y_pred"], groups=result["subject_groups"],
            n_resamples=2000, seed=args.seed
        )
        rows.append({
            "model": model.model_name, "variant": args.variant, "protocol": protocol,
            "d_beats": distance, "seed": args.seed, "n_test": result["n_test"],
            "accuracy": result["accuracy"], "ci_low": low, "ci_high": high,
            "trained_max_d": max(args.train_distances),
            "distance_seen_in_train": distance in args.train_distances,
            "train_distances": ",".join(str(value) for value in args.train_distances),
            "test_distances": ",".join(str(value) for value in args.test_distances),
            "attn_impl": getattr(model, "attn_impl", "not_applicable"),
            "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
            "gpu": get_hardware_info()["gpu"],
            "config_sha256": sha256_file(args.config),
            "timestamp": utc_timestamp(),
            "git_commit": get_git_commit(),
        })
    init_result_ledgers(results_root)
    for row in rows:
        row["run_id"] = run_id
    metadata_path = results_root / "metadata" / f"{run_id}.json"
    write_json_atomic(metadata_path, {
        "run_id": run_id,
        "variant": args.variant,
        "config_sha256": sha256_file(args.config),
        "config": config,
        "git_commit": get_git_commit(),
        "timestamp": utc_timestamp(),
        "protocol": protocol,
        "train_distances": list(args.train_distances),
        "test_distances": list(args.test_distances),
        "examples_per_key": args.examples_per_key,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_score,
        "checkpoint": str(checkpoint_path),
        "history": history,
        "hardware": get_hardware_info(),
        "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
        "attention_impl": getattr(model, "attn_impl", "not_applicable"),
    })
    result_path = results_root / "probe.csv"
    for row in rows:
        if int(row["d_beats"]) not in completed_distances:
            append_csv_row(result_path, row, PROBE_COLUMNS)
    print(rows)

if __name__ == "__main__":
    main()
