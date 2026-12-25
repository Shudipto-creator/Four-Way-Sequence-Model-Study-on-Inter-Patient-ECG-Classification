"""Train, resume, and evaluate the registered synthetic exact-recall probe."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from ecgstudy.data.probe import RecallProbeDataset
from ecgstudy.experiment import (
    validate_g1_data_approval,
    validate_training_gate_approvals,
)
from ecgstudy.models.factory import build_model
from ecgstudy.probe import evaluate_probe, bootstrap_accuracy_interval_multiway
from ecgstudy.utils import (
    PROBE_COLUMNS,
    append_csv_row,
    get_git_commit,
    get_hardware_info,
    init_result_ledgers,
    load_yaml,
    set_seed,
    sha256_file,
    utc_timestamp,
    write_json_atomic,
)


def existing_rows(
    path: Path, run_id: str, git_commit: str, config_hash: str
) -> dict[int, dict]:
    if not path.is_file():
        return {}
    found = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("run_id") != run_id:
                continue
            if row.get("git_commit") != git_commit or row.get("config_sha256") != config_hash:
                raise RuntimeError(
                    f"Probe ledger has stale provenance for {run_id}. "
                    "Do not reuse the old result directory."
                )
            prediction_path = Path(row.get("predictions_file", ""))
            if not prediction_path.is_file() or prediction_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Probe ledger row has no prediction artifact: {prediction_path}"
                )
            distance = int(row["d_beats"])
            if distance in found:
                raise RuntimeError(
                    f"Duplicate probe ledger rows for {run_id} at distance {distance}."
                )
            found[distance] = row
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--examples-per-key", type=int, default=64)
    parser.add_argument("--train-distances", nargs="+", type=int, default=[2, 8, 32, 128, 512])
    parser.add_argument("--test-distances", nargs="+", type=int, default=[2, 8, 32, 128, 512, 1024])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variant",
        choices=["full", "local_only", "summary_only", "no_gate", "mamba_only", "attention_only"],
        default="full",
    )
    parser.add_argument(
        "--implementation", choices=["auto", "kernel", "fallback"], default="auto"
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.examples_per_key < 1:
        raise ValueError("epochs and examples_per_key must be positive.")
    if not args.train_distances or not args.test_distances:
        raise ValueError("Both train and test distance lists must be non-empty.")
    if len(set(args.train_distances)) != len(args.train_distances):
        raise ValueError("Training distances must be unique.")
    if len(set(args.test_distances)) != len(args.test_distances):
        raise ValueError("Test distances must be unique.")
    if any(value < 1 for value in args.train_distances + args.test_distances):
        raise ValueError("Probe distances must be positive numbers of beats.")
    if args.model != "hybrid" and args.variant != "full":
        raise ValueError("Hybrid variants can only be used with --model hybrid.")

    config = load_yaml(args.config)
    protocol = config.get("protocol", "strict_subject")
    if protocol != "strict_subject":
        raise ValueError("The registered recall probe requires the strict_subject patient split.")

    config_hash = sha256_file(args.config)
    current_commit = get_git_commit()
    index = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    signals = Path(config["paths"]["processed_data"]) / "signals"
    validate_g1_data_approval(args.config, config, index)
    validate_training_gate_approvals(
        args.config, config, 3.0, purpose="probe"
    )
    model_config = dict(config)
    model_config["model"] = dict(config["model"])
    model_config["model"]["mamba"] = dict(config["model"]["mamba"])
    model_config["model"]["mamba"]["implementation"] = args.implementation
    model_config["model"]["hybrid"] = dict(config["model"]["hybrid"])
    model_config["model"]["hybrid"]["implementation"] = args.implementation

    set_seed(args.seed)
    model = build_model(
        args.model,
        model_config,
        num_classes=2,
        readout_mode="query",
        variant=args.variant,
    )
    uses_mamba = args.model == "mamba" or (
        args.model == "hybrid" and args.variant != "attention_only"
    )
    effective_mamba_impl = (
        getattr(model, "mamba_impl", "not_applicable")
        if uses_mamba else "not_used"
    )
    maximum_probe_tokens = (max(args.train_distances + args.test_distances) + 2) * int(
        np.ceil(288 / int(config["model"].get("patch_size", 8)))
    )
    if (
        uses_mamba
        and maximum_probe_tokens > 64
        and effective_mamba_impl == "fallback"
    ):
        raise RuntimeError(
            f"The registered probe creates {maximum_probe_tokens} tokens at its "
            "largest distance. Mamba and Mamba based hybrid variants require the "
            "official CUDA selective-scan kernel above 64 tokens. The pure-PyTorch "
            "fallback is reserved for small unit tests and synthetic smoke checks."
        )

    distance_slug = "_".join(str(value) for value in args.train_distances)
    run_id = (
        f"probe_{args.model}_{args.variant}_train{distance_slug}_"
        f"ex{args.examples_per_key}_ep{args.epochs}_{effective_mamba_impl}_"
        f"cfg{config_hash[:10]}_rev{current_commit[:8]}_seed{args.seed}_{protocol}"
    )
    results_root = Path(config["paths"]["results"])
    init_result_ledgers(results_root)
    ledger_path = results_root / "probe.csv"
    previous_rows = existing_rows(
        ledger_path, run_id, current_commit, config_hash
    )
    missing_distances = [
        distance for distance in args.test_distances
        if distance not in previous_rows
    ]
    if not missing_distances:
        print(f"All requested distances are already recorded for {run_id}.")
        return

    datasets = {
        "train": {
            distance: RecallProbeDataset(
                index, signals, "train", distance,
                args.examples_per_key, args.seed + distance,
            )
            for distance in args.train_distances
        },
        "validation": {
            distance: RecallProbeDataset(
                index, signals, "validation", distance,
                args.examples_per_key, args.seed + 10000 + distance,
            )
            for distance in args.train_distances
        },
    }

    subject_sets = {
        split_name: set(next(iter(distance_map.values())).record_to_subject.values())
        for split_name, distance_map in datasets.items()
    }
    overlap = subject_sets["train"] & subject_sets["validation"]
    if overlap:
        raise RuntimeError(
            f"Probe patient leakage between train and validation: {sorted(overlap)}"
        )

    train_set = ConcatDataset(list(datasets["train"].values()))
    val_set = ConcatDataset(list(datasets["validation"].values()))
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    checkpoint_path = (
        Path(config["paths"]["checkpoints"]) / f"{run_id}.pt"
    )
    metadata_path = results_root / "metadata" / f"{run_id}.json"
    checkpoint_payload = None
    previous_metadata = None
    if checkpoint_path.exists() != metadata_path.exists():
        raise RuntimeError(
            f"Incomplete probe checkpoint metadata pair for {run_id}. "
            "Preserve the artifacts and inspect the interrupted run."
        )
    if checkpoint_path.is_file() and metadata_path.is_file():
        import json
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = {
            "run_id": run_id,
            "git_commit": current_commit,
            "config_sha256": config_hash,
            "train_distances": list(args.train_distances),
            "examples_per_key": args.examples_per_key,
            "epochs_requested": args.epochs,
            "variant": args.variant,
            "mamba_impl": effective_mamba_impl,
        }
        mismatched = [
            key for key, value in expected.items()
            if previous_metadata.get(key) != value
        ]
        if mismatched:
            raise RuntimeError(
                f"Probe checkpoint metadata is stale for {run_id}: {mismatched}. "
                "Use a new run ID or preserve and inspect the existing artifacts."
            )
        checkpoint_payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        checkpoint_expected = {
            "run_id": run_id,
            "git_commit": current_commit,
            "config_sha256": config_hash,
            "train_distances": list(args.train_distances),
            "seed": args.seed,
            "variant": args.variant,
            "mamba_impl": effective_mamba_impl,
        }
        checkpoint_mismatches = [
            key for key, value in checkpoint_expected.items()
            if checkpoint_payload.get(key) != value
        ]
        if checkpoint_mismatches or "model_state_dict" not in checkpoint_payload:
            raise RuntimeError(
                f"Probe checkpoint payload is invalid for {run_id}: {checkpoint_mismatches}."
            )
        model.load_state_dict(checkpoint_payload["model_state_dict"])
        print(
                f"Resuming test evaluation from the validated checkpoint "
                f"{checkpoint_path.name}."
            )

    history = (
        previous_metadata.get("history", [])
        if checkpoint_payload is not None and previous_metadata is not None else []
    )
    if checkpoint_payload is None:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=5e-4, weight_decay=0.01
        )
        criterion = torch.nn.CrossEntropyLoss()
        best_score, best_state, best_epoch = -1.0, None, 0
        for epoch in range(args.epochs):
            model.train()
            for x, y, metadata in train_loader:
                x, y = x.to(device), y.to(device)
                center = metadata["center_sample"].to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x, center_sample=center)
                loss = criterion(logits.float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            correct, total = 0, 0
            with torch.inference_mode():
                for x, y, metadata in val_loader:
                    logits = model(
                        x.to(device),
                        center_sample=metadata["center_sample"].to(device),
                    )
                    correct += int((logits.argmax(-1).cpu() == y).sum())
                    total += len(y)
            score = correct / max(total, 1)
            history.append({"epoch": epoch + 1, "validation_accuracy": score})
            if score > best_score:
                best_score, best_epoch = score, epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            print(f"epoch={epoch + 1} validation_accuracy={score:.4f}")

        if best_state is None:
            raise RuntimeError("Probe training did not produce a valid checkpoint.")
        model.load_state_dict(best_state)
        checkpoint_payload = {
            "run_id": run_id,
            "git_commit": current_commit,
            "model_state_dict": best_state,
            "best_val_accuracy": best_score,
            "best_epoch": best_epoch,
            "train_distances": list(args.train_distances),
            "seed": args.seed,
            "config_sha256": config_hash,
            "seed": args.seed,
            "variant": args.variant,
            "mamba_impl": effective_mamba_impl,
            "history": history,
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_payload, checkpoint_path)
    else:
        best_score = float(checkpoint_payload["best_val_accuracy"])
        best_epoch = int(checkpoint_payload["best_epoch"])
        model.load_state_dict(checkpoint_payload["model_state_dict"])

    # Construct held out probe sequences only after the validation selected checkpoint is fixed.
    datasets["test"] = {
        distance: RecallProbeDataset(
            index, signals, "test", distance,
            args.examples_per_key, args.seed + 20000 + distance,
        )
        for distance in missing_distances
    }
    subject_sets["test"] = set(
        next(iter(datasets["test"].values())).record_to_subject.values()
    ) if datasets["test"] else set()
    for split_name in ("train", "validation"):
        overlap = subject_sets[split_name] & subject_sets["test"]
        if overlap:
            raise RuntimeError(
                f"Probe patient leakage between {split_name} and test: {sorted(overlap)}"
            )

    prediction_dir = results_root / "preds"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    new_rows = []
    test_distances_completed = set(previous_rows)

    for distance, dataset in datasets["test"].items():
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        result = evaluate_probe(model, loader, device)
        low, high = bootstrap_accuracy_interval_multiway(
            result["y_true"],
            result["y_pred"],
            key_groups=result["key_subject_groups"],
            filler_groups=result["filler_subject_groups"],
            n_resamples=int(config["evaluation"].get("bootstrap_resamples", 2000)),
            seed=args.seed + distance,
        )
        prediction_path = prediction_dir / f"{run_id}_d{distance}.npz"
        np.savez_compressed(
            prediction_path,
            y_true=result["y_true"],
            y_pred=result["y_pred"],
            subject_groups=result["subject_groups"],
            key_subject_groups=result["key_subject_groups"],
            filler_subject_groups=result["filler_subject_groups"],
            key_records=result["key_records"],
            key_samples=result["key_samples"],
            filler_records=result["filler_records"],
            filler_samples=result["filler_samples"],
        )
        row = {
            "run_id": run_id,
            "model": model.model_name,
            "variant": args.variant,
            "protocol": protocol,
            "d_beats": distance,
            "seed": args.seed,
            "n_test": result["n_test"],
            "accuracy": result["accuracy"],
            "ci_low": low,
            "ci_high": high,
            "trained_max_d": max(args.train_distances),
            "distance_seen_in_train": distance in args.train_distances,
            "train_distances": ",".join(str(value) for value in args.train_distances),
            "test_distances": ",".join(str(value) for value in args.test_distances),
            "attn_impl": getattr(model, "attn_impl", "not_applicable"),
            "mamba_impl": effective_mamba_impl,
            "gpu": get_hardware_info()["gpu"],
            "config_sha256": config_hash,
            "predictions_file": str(prediction_path),
            "timestamp": utc_timestamp(),
            "git_commit": current_commit,
        }
        append_csv_row(ledger_path, row, PROBE_COLUMNS)
        new_rows.append(row)
        test_distances_completed.add(distance)
        print({
            "distance": distance,
            "accuracy": result["accuracy"],
            "ci": [low, high],
            "prediction_file": str(prediction_path),
        })

    import json
    write_json_atomic(metadata_path, {
        "run_id": run_id,
        "variant": args.variant,
        "model": model.model_name,
        "config_sha256": config_hash,
        "config": config,
        "git_commit": get_git_commit(),
        "timestamp": utc_timestamp(),
        "protocol": protocol,
        "train_distances": list(args.train_distances),
        "test_distances_requested": list(args.test_distances),
        "test_distances_completed": sorted(test_distances_completed),
        "examples_per_key": args.examples_per_key,
        "epochs_requested": args.epochs,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_score,
        "checkpoint": str(checkpoint_path),
        "history": history or checkpoint_payload.get("history", []),
        "hardware": get_hardware_info(),
        "mamba_impl": effective_mamba_impl,
        "attention_impl": getattr(model, "attn_impl", "not_applicable"),
        "subject_groups": {
            name: sorted(values) for name, values in subject_sets.items()
        },
        "probe_independence_design": (
            "Each sequence uses one KEY patient and one distinct N-only filler "
            "donor patient. Filler beat annotations are distinct within each "
            "sequence and may be reused across sequences. Donor patient IDs are "
            "retained. Confidence intervals independently resample KEY and "
            "filler patient roles using a two way pigeonhole bootstrap."
        ),
        "new_rows": new_rows,
    })
    print(f"Saved {len(new_rows)} new probe result rows for {run_id}.")


if __name__ == "__main__":
    main()
