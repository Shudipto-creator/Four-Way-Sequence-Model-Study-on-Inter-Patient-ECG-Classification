"""Select supplemental learning rates using validation data and the registered budget."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ecgstudy.supplemental import (
    build_supplemental_dataset,
    build_supplemental_loader,
    build_supplemental_model_for_context,
    gate_report_path,
    load_supplemental_context,
    read_supplemental_gate,
    supplemental_context_keys,
    supplemental_root,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import set_seed, utc_timestamp, write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity")
    read_supplemental_gate(context, "G3_overfit")
    read_supplemental_gate(
        context, "G4_approval",
        expected_status="approved_after_measured_budget_review",
    )

    base = context["base_config"]
    training = base["training"]
    supp = context["supplemental_config"]
    window = float(supp["learning_rate_selection_window_seconds"])
    seed = int(supp["learning_rate_selection_seed"])
    batch_size = int(training.get("micro_batch_size", 32))
    effective_batch = int(training.get("effective_batch_size", 128))
    accumulation = max(1, math.ceil(effective_batch / batch_size))
    normal_cap = int(base["data"]["mitbih"].get("epoch_cap_n", 20000))
    train_results = {}

    for model_name in context["models"]:
        set_seed(seed)
        train_ds = build_supplemental_dataset(context, model_name, "train", window)
        validation_ds = build_supplemental_dataset(context, model_name, "validation", window)
        train_loader = build_supplemental_loader(
            train_ds, base, shuffle=True, seed=seed
        )
        validation_loader = build_supplemental_loader(
            validation_ds, base, shuffle=False, seed=seed
        )
        weights = inverse_frequency_weights(
            train_ds.labels,
            len(context["primary_classes"]),
            float(training.get("class_weight_clip", 20.0)),
            normal_cap=normal_cap,
        )
        trials = []
        for learning_rate in context["learning_rate_grid"]:
            set_seed(seed)
            model = build_supplemental_model_for_context(context, model_name)
            trainer = Trainer(
                model,
                learning_rate=float(learning_rate),
                weight_decay=float(training["weight_decay"]),
                class_weights=weights,
                gradient_clip=float(training["gradient_clip_norm"]),
                accumulation_steps=accumulation,
                warmup_fraction=float(training["warmup_fraction"]),
                precision=str(training.get("mixed_precision", "auto")),
            )
            fit = trainer.fit(
                train_loader,
                validation_loader,
                epochs=int(training["max_epochs"]),
                patience=int(training["early_stopping_patience"]),
                checkpoint_path=None,
            )
            trials.append({
                "learning_rate": float(learning_rate),
                "best_validation_macro_f1": float(fit["best_val_macro_f1"]),
                "best_epoch": int(fit["best_epoch"]),
                "epochs_run": int(fit["epochs_run"]),
                "precision_mode": fit["precision_mode"],
                "train_time_s": float(fit["train_time_s"]),
            })
            del trainer, model

        best_score = max(row["best_validation_macro_f1"] for row in trials)
        selected = min(
            row["learning_rate"]
            for row in trials
            if row["best_validation_macro_f1"] == best_score
        )
        train_results[model_name] = {
            "learning_rate": selected,
            "best_validation_macro_f1": best_score,
            "selection_rule": "highest validation macro F1, ties prefer lower learning rate",
            "trials": trials,
        }
        print(model_name, train_results[model_name])

    payload = {
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "timestamp": utc_timestamp(),
        "selection_window_seconds": window,
        "selection_seed": seed,
        "learning_rate_grid": list(context["learning_rate_grid"]),
        "validation_only": True,
        "test_records_touched": False,
        "contexts_by_model": {
            name: list(supplemental_context_keys(context, name))
            for name in context["models"]
        },
        "selection_loader_window_seconds": {
            name: window for name in context["models"]
        },
        "models": train_results,
    }
    target = supplemental_root(base) / "learning_rates.json"
    write_json_atomic(target, payload)
    print({"selected_learning_rates": target, "models": train_results})


if __name__ == "__main__":
    main()
