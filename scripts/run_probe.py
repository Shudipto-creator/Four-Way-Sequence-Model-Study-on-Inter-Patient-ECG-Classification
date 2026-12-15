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
from ecgstudy.utils import get_git_commit, load_yaml, set_seed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--examples-per-key", type=int, default=64)
    parser.add_argument("--train-distances", nargs="+", type=int, default=[2, 8, 32, 128, 512])
    parser.add_argument("--test-distances", nargs="+", type=int, default=[2, 8, 32, 128, 512, 1024])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--implementation", choices=["auto", "kernel", "fallback"], default="auto")
    args = parser.parse_args()
    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    index = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    signals = Path(config["paths"]["processed_data"]) / "signals"
    if not args.train_distances or not args.test_distances:
        raise ValueError("Both train and test distance lists must be non-empty")
    if any(distance < 1 for distance in args.train_distances + args.test_distances):
        raise ValueError("Probe distances must be positive numbers of beats")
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
    train_set = ConcatDataset(list(datasets["train"].values()))
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    val_set = ConcatDataset(list(datasets["validation"].values()))
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    model_config = dict(config)
    model_config["model"] = dict(config["model"])
    model_config["model"]["mamba"] = dict(config["model"]["mamba"])
    model_config["model"]["mamba"]["implementation"] = args.implementation
    # One 288-sample heartbeat is one sequence token in this memory probe.
    model_config["model"]["patch_size"] = 288
    model_config["model"]["hybrid"] = dict(config["model"]["hybrid"])
    model_config["model"]["hybrid"]["implementation"] = args.implementation
    set_seed(args.seed)
    model = build_model(args.model, model_config, num_classes=2, readout_mode="query")
    if args.model in {"mamba", "hybrid"} and max(args.test_distances) > 8 and model.mamba_impl == "fallback":
        raise RuntimeError(
            "The long-range Mamba probe requires the official CUDA selective-scan kernel. "
            "The pure-PyTorch fallback is for unit tests and small synthetic checks only."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    best_score, best_state = -1.0, None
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
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch+1} validation_accuracy={score:.4f}")
    if best_state is None:
        raise RuntimeError("Probe training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    checkpoint_path = Path(config["paths"]["checkpoints"]) / f"probe_{args.model}_seed{args.seed}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "best_val_accuracy": best_score}, checkpoint_path)
    rows = []
    for distance, dataset in datasets["test"].items():
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        result = evaluate_probe(model, loader, device)
        low, high = bootstrap_accuracy_interval(
            result["y_true"], result["y_pred"], groups=result["subject_groups"],
            n_resamples=2000, seed=args.seed
        )
        rows.append({
            "model": model.model_name, "variant": "full", "protocol": protocol,
            "d_beats": distance, "seed": args.seed, "n_test": result["n_test"],
            "accuracy": result["accuracy"], "ci_low": low, "ci_high": high,
            "trained_max_d": max(args.train_distances),
            "distance_seen_in_train": distance in args.train_distances,
            "attn_impl": getattr(model, "attn_impl", "not_applicable"),
            "git_commit": get_git_commit(),
        })
    result_path = Path(config["paths"]["results"]) / "probe.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["model","variant","protocol","d_beats","seed","n_test","accuracy","ci_low","ci_high","trained_max_d","distance_seen_in_train","attn_impl","git_commit"]
    exists = result_path.exists() and result_path.stat().st_size > 0
    with result_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(rows)

if __name__ == "__main__":
    main()
