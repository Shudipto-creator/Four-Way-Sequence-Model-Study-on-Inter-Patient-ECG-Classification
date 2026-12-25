"""Train and evaluate one PTB-XL multi-label superclass condition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from ecgstudy.data.ptbxl import PTBXLDataset
from ecgstudy.experiment import RUN_COLUMNS
from ecgstudy.models.factory import build_model, count_parameters
from ecgstudy.ptbxl_train import PTBXLTrainer
from ecgstudy.utils import (
    append_csv_row,
    get_git_commit,
    get_hardware_info,
    init_result_ledgers,
    load_yaml,
    sha256_file,
    set_seed,
    utc_timestamp,
    write_json_atomic,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True
    )
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default="data/raw/ptbxl")
    args = parser.parse_args()

    config = load_yaml(args.config)
    lr_path = Path("configs/learning_rates.json")
    if not lr_path.is_file():
        raise FileNotFoundError(
            "Learning rates have not been selected. Run scripts/select_learning_rates.py first."
        )
    lr_json = json.loads(lr_path.read_text(encoding="utf-8"))
    if lr_json.get("config_sha256") != sha256_file(args.config):
        raise RuntimeError(
            "Selected learning rates do not match this configuration. "
            "Rerun scripts/select_learning_rates.py."
        )
    if lr_json.get("git_commit") != get_git_commit():
        raise RuntimeError(
            "Selected learning rates were produced by another source revision. "
            "Rerun scripts/select_learning_rates.py."
        )
    model_key = args.model.lower().replace("-", "_")
    try:
        learning_rate = float(lr_json["models"][model_key]["learning_rate"])
    except KeyError as exc:
        raise KeyError(f"No validation-selected learning rate for {model_key}") from exc

    threshold = float(config["data"]["ptbxl"].get("likelihood_threshold", 0.0))
    datasets = {
        split: PTBXLDataset(args.data_root, split, args.sampling_rate, threshold)
        for split in ("train", "validation")
    }
    train_cfg = config["training"]
    batch_size = int(train_cfg.get("micro_batch_size", 32))
    effective_batch = int(train_cfg.get("effective_batch_size", 128))
    accumulation_steps = max(1, int(np.ceil(effective_batch / batch_size)))
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=False,
        )
        for split, dataset in datasets.items()
    }

    set_seed(args.seed)
    model = build_model(
        args.model, config, input_channels=12, num_classes=5, readout_mode="global"
    )
    if (
        args.model in {"mamba", "hybrid"}
        and model.mamba_impl == "fallback"
        and not bool(config["model"].get("allow_slow_fallback_training", False))
    ):
        raise RuntimeError(
            "PTB-XL Mamba and hybrid training requires the official CUDA selective-scan kernel."
        )
    trainer = PTBXLTrainer(
        model,
        learning_rate=learning_rate,
        weight_decay=float(train_cfg["weight_decay"]),
        gradient_clip=float(train_cfg["gradient_clip_norm"]),
        precision=str(train_cfg.get("mixed_precision", "auto")),
        accumulation_steps=accumulation_steps,
        warmup_fraction=float(train_cfg.get("warmup_fraction", 0.05)),
    )

    run_id = f"ptbxl_{args.model}_{args.sampling_rate}hz_seed{args.seed}"
    checkpoint = Path(config["paths"]["checkpoints"]) / f"{run_id}.pt"
    fit = trainer.fit(
        loaders["train"],
        loaders["validation"],
        int(train_cfg["max_epochs"]),
        int(train_cfg["early_stopping_patience"]),
        checkpoint,
    )
    # The held out fold is opened only after validation has selected the checkpoint.
    test_dataset = PTBXLDataset(
        args.data_root, "test", args.sampling_rate, threshold
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)), pin_memory=False,
    )
    test_metrics, y_true, probabilities = trainer.evaluate(
        test_loader, fit["thresholds"]
    )

    result_root = Path(config["paths"]["results"])
    init_result_ledgers(result_root)
    predictions_dir = result_root / "preds"
    history_dir = result_root / "history"
    metadata_dir = result_root / "metadata"
    for directory in (predictions_dir, history_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    prediction_path = predictions_dir / f"{run_id}.npz"
    np.savez_compressed(
        prediction_path,
        y_true=y_true,
        probabilities=probabilities,
        thresholds=fit["thresholds"],
        ecg_ids=test_dataset.ecg_ids,
    )
    history_path = history_dir / f"{run_id}.csv"
    import pandas as pd
    pd.DataFrame(fit["history"]).to_csv(history_path, index=False)

    hardware = get_hardware_info()
    config_hash = sha256_file(args.config)
    metadata_path = metadata_dir / f"{run_id}.json"
    write_json_atomic(metadata_path, {
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "config_sha256": config_hash,
        "config": config,
        "dataset": "PTB-XL",
        "sampling_rate_hz": args.sampling_rate,
        "folds": {
            "train": [1, 2, 3, 4, 5, 6, 7, 8],
            "validation": [9],
            "test": [10],
        },
        "train_ecg_ids": datasets["train"].ecg_ids.tolist(),
        "validation_ecg_ids": datasets["validation"].ecg_ids.tolist(),
        "test_ecg_ids": test_dataset.ecg_ids.tolist(),
        "training": {**fit, "thresholds": fit["thresholds"].tolist()},
        "hardware": hardware,
        "checkpoint": str(checkpoint),
        "history": str(history_path),
        "predictions": str(prediction_path),
        "test_metrics": test_metrics,
    })

    length_samples = 1000 if args.sampling_rate == 100 else 5000
    row = {
        "run_id": run_id,
        "timestamp": utc_timestamp(),
        "git_commit": get_git_commit(),
        "protocol": "ptbxl_strat_fold",
        "dataset": "PTB-XL",
        "task": "five diagnostic superclasses",
        "model": model.model_name,
        "variant": "full",
        "window_s": 10.0,
        "sampling_rate_hz": args.sampling_rate,
        "length_samples": length_samples,
        "tokens": int(np.ceil(length_samples / model.stem.patch_size)),
        "patch": model.stem.patch_size,
        "seed": args.seed,
        "lr": learning_rate,
        "effective_batch": effective_batch,
        "params": count_parameters(model),
        "epochs_run": fit["epochs_run"],
        "best_epoch": fit["best_epoch"],
        "val_macro_f1": fit["best_val_macro_f1"],
        "val_primary_metric": fit["best_val_macro_auroc"],
        "test_macro_f1_4": "",
        "test_macro_f1_5": test_metrics["macro_f1"],
        "test_primary_metric": test_metrics["macro_auroc"],
        "f1_N": "",
        "f1_S": "",
        "f1_V": "",
        "f1_F": "",
        "f1_Q": "",
        "prec_N": "", "rec_N": "", "prec_S": "", "rec_S": "",
        "prec_V": "", "rec_V": "", "prec_F": "", "rec_F": "",
        "prec_Q": "", "rec_Q": "",
        "support_N": "", "support_S": "", "support_V": "",
        "support_F": "", "support_Q": "",
        "test_auroc": test_metrics["macro_auroc"],
        "train_time_s": fit["train_time_s"],
        "epoch_time_s": fit["mean_epoch_time_s"],
        "train_epoch_time_s": fit["mean_train_epoch_time_s"],
        "train_samples_per_epoch": fit["mean_samples_per_epoch"],
        "train_throughput_sps": fit["mean_train_throughput_sps"],
        "gpu": hardware["gpu"],
        "precision_mode": fit["precision_mode"],
        "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
        "attn_impl": getattr(model, "attn_impl", "not_applicable"),
        "epoch_cap_N": "",
        "config_sha256": config_hash,
        "notes": (
            "PTB-XL primary metric is macro AUROC. Macro F1 thresholds were selected "
            "on validation only. 100 Hz and 500 Hz are resolution, not duration, conditions."
        ),
    }
    append_csv_row(result_root / "runs.csv", row, RUN_COLUMNS)
    print(json.dumps({
        "run_id": run_id,
        "test_metrics": test_metrics,
        "thresholds": fit["thresholds"].tolist(),
        "metadata": str(metadata_path),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
