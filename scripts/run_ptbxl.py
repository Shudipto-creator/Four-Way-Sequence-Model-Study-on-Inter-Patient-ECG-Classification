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
from ecgstudy.utils import append_csv_row, get_git_commit, get_hardware_info, init_result_ledgers, load_yaml, set_seed, sha256_file, utc_timestamp

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", choices=["bilstm", "transformer", "mamba", "hybrid"], required=True)
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default="data/raw/ptbxl")
    args = parser.parse_args()
    config = load_yaml(args.config)
    lr_json = json.loads(Path("configs/learning_rates.json").read_text(encoding="utf-8"))
    model_key = args.model.lower().replace("-", "_")
    learning_rate = float(lr_json["models"][model_key]["learning_rate"])
    threshold = float(config["data"]["ptbxl"].get("likelihood_threshold", 0.0))
    datasets = {
        split: PTBXLDataset(args.data_root, split, args.sampling_rate, threshold)
        for split in ("train", "validation", "test")
    }
    batch_size = int(config["training"].get("micro_batch_size", 32))
    loaders = {
        key: DataLoader(ds, batch_size=batch_size, shuffle=(key == "train"),
                        num_workers=int(config["training"].get("num_workers", 0)))
        for key, ds in datasets.items()
    }
    set_seed(args.seed)
    model = build_model(args.model, config, input_channels=12, num_classes=5, readout_mode="global")
    trainer = PTBXLTrainer(
        model, learning_rate=learning_rate,
        weight_decay=float(config["training"]["weight_decay"]),
        gradient_clip=float(config["training"]["gradient_clip_norm"]),
        precision=str(config["training"].get("mixed_precision", "auto")),
    )
    run_id = f"ptbxl_{args.model}_{args.sampling_rate}hz_seed{args.seed}"
    checkpoint = Path(config["paths"]["checkpoints"]) / f"{run_id}.pt"
    fit = trainer.fit(
        loaders["train"], loaders["validation"],
        int(config["training"]["max_epochs"]),
        int(config["training"]["early_stopping_patience"]), checkpoint,
    )
    test, y_true, probabilities = trainer.evaluate(loaders["test"], fit["thresholds"])
    result_root = Path(config["paths"]["results"])
    (result_root / "preds").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        result_root / "preds" / f"{run_id}.npz",
        y_true=y_true, probabilities=probabilities,
        thresholds=fit["thresholds"], ecg_ids=datasets["test"].ecg_ids,
    )
    init_result_ledgers(result_root)
    hardware = get_hardware_info()
    row = {
        "run_id": run_id, "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
        "protocol": "ptbxl_strat_fold", "dataset": "PTB-XL", "task": "five diagnostic superclasses",
        "model": model.model_name, "variant": "full", "window_s": 10.0,
        "length_samples": 1000 if args.sampling_rate == 100 else 5000,
        "tokens": int(np.ceil((1000 if args.sampling_rate == 100 else 5000) / model.stem.patch_size)),
        "patch": model.stem.patch_size, "seed": args.seed, "lr": learning_rate,
        "effective_batch": batch_size, "params": count_parameters(model),
        "epochs_run": fit["epochs_run"], "best_epoch": fit["best_epoch"],
        "val_macro_f1": fit["best_val_macro_f1"], "test_macro_f1_4": test["macro_f1"],
        "test_macro_f1_5": test["macro_f1"], "test_auroc": test["macro_auroc"],
        "train_time_s": fit["train_time_s"], "gpu": hardware["gpu"],
        "precision_mode": fit["precision_mode"], "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
        "attn_impl": getattr(model, "attn_impl", "not_applicable"),
        "config_sha256": sha256_file(args.config),
        "notes": "PTB-XL thresholds selected on validation only; 100 Hz versus 500 Hz is resolution stress test.",
    }
    append_csv_row(result_root / "runs.csv", row, RUN_COLUMNS)
    print(json.dumps({"run_id": run_id, "test": test, "thresholds": fit["thresholds"].tolist()}, indent=2))

if __name__ == "__main__":
    main()
