"""Select validation only learning rates for the three supplemental ECG controls."""
from __future__ import annotations

import argparse
import json

from ecgstudy.models.supplemental import build_supplemental_model
from ecgstudy.supplemental import (
    SUPPLEMENTAL_MODEL_NAMES,
    build_supplemental_dataset,
    build_supplemental_loader,
    build_supplemental_model_for_context,
    load_supplemental_context,
    read_supplemental_gate,
    read_supplemental_g4_approval,
    gate_report_path,
    validate_supplemental_learning_rate_payload,
    write_supplemental_gate,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import set_seed, sha256_file, utc_timestamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    read_supplemental_gate(context, "G3_overfit", expected_status="PASS")
    g4_approval = read_supplemental_g4_approval(context)
    g4_approval_sha256 = sha256_file(gate_report_path(context, "G4_approval"))

    base = context["base_config"]
    training = base["training"]
    selection_window = float(
        context["supplemental_config"]["learning_rate_selection_window_seconds"]
    )
    selection_seed = int(context["learning_rate_selection_seed"])
    max_epochs = int(training["max_epochs"])
    patience = int(training["early_stopping_patience"])
    grid = list(context["learning_rate_grid"])
    output = {
        "status": "validation_selected",
        "timestamp": utc_timestamp(),
        "git_commit": context["git_commit"],
        "base_config_sha256": context["base_config_sha256"],
        "supplemental_config_sha256": context["supplemental_config_sha256"],
        "g4_approval_sha256": g4_approval_sha256,
        "selection_window_seconds": selection_window,
        "selection_seed": selection_seed,
        "learning_rate_grid": grid,
        "validation_only": True,
        "test_records_touched": False,
        "contexts_by_model": {
            name: list(__import__("ecgstudy.supplemental", fromlist=["supplemental_context_keys"]).supplemental_context_keys(context, name))
            for name in context["models"]
        },
        "selection_loader_window_seconds": {
            name: selection_window for name in context["models"]
        },
        "selection_rule": (
            "Choose highest validation macro F1 across N, S, V, F; exact ties choose "
            "the numerically lower learning rate."
        ),
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "models": {},
    }

    for model_name in context["models"]:
        train_dataset = build_supplemental_dataset(
            context, model_name, "train", selection_window
        )
        validation_dataset = build_supplemental_dataset(
            context, model_name, "validation", selection_window
        )
        train_loader = build_supplemental_loader(
            train_dataset, base, shuffle=True, seed=selection_seed
        )
        validation_loader = build_supplemental_loader(
            validation_dataset, base, shuffle=False, seed=selection_seed
        )
        class_weights = inverse_frequency_weights(
            train_dataset.labels,
            len(context["primary_classes"]),
            float(training.get("class_weight_clip", 20.0)),
            normal_cap=int(base["data"]["mitbih"].get("epoch_cap_n", 20000)),
        )

        trials = []
        for learning_rate in grid:
            set_seed(selection_seed)
            model = build_supplemental_model_for_context(context, model_name)
            trainer = Trainer(
                model,
                learning_rate=float(learning_rate),
                weight_decay=float(training["weight_decay"]),
                class_weights=class_weights,
                gradient_clip=float(training["gradient_clip_norm"]),
                accumulation_steps=max(
                    1,
                    int(
                        (int(training.get("effective_batch_size", 128))
                         + int(training.get("micro_batch_size", 32)) - 1)
                        // int(training.get("micro_batch_size", 32))
                    ),
                ),
                warmup_fraction=float(training["warmup_fraction"]),
                precision=str(training.get("mixed_precision", "auto")),
            )
            fitted = trainer.fit(
                train_loader,
                validation_loader,
                epochs=max_epochs,
                patience=patience,
                checkpoint_path=None,
            )
            trials.append({
                "learning_rate": float(learning_rate),
                "best_validation_macro_f1": float(fitted["best_val_macro_f1"]),
                "best_epoch": int(fitted["best_epoch"]),
                "epochs_run": int(fitted["epochs_run"]),
                "mean_epoch_time_s": float(fitted["mean_epoch_time_s"]),
                "precision_mode": fitted["precision_mode"],
            })
            print(model_name, trials[-1])
            del model, trainer

        best_score = max(item["best_validation_macro_f1"] for item in trials)
        selected_lr = min(
            item["learning_rate"]
            for item in trials
            if item["best_validation_macro_f1"] == best_score
        )
        output["models"][model_name] = {
            "learning_rate": selected_lr,
            "best_validation_macro_f1": best_score,
            "trials": trials,
        }

    selected = validate_supplemental_learning_rate_payload(context, output)
    output["selected_learning_rates"] = selected
    path = write_supplemental_gate(context, "G5_learning_rates", output)
    print(json.dumps({
        "status": output["status"],
        "selected_learning_rates": selected,
        "test_records_touched": False,
        "gate": str(path),
    }, indent=2))


if __name__ == "__main__":
    main()
