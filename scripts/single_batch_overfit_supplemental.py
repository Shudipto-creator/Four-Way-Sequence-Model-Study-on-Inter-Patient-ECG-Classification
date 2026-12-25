"""Run a separate single batch overfit gate for supplemental ECG controls."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ecgstudy.supplemental import (
    balanced_indices,
    build_supplemental_dataset,
    build_supplemental_model_for_context,
    gate_report_path,
    load_supplemental_context,
    read_supplemental_gate,
    write_supplemental_gate,
)
from ecgstudy.utils import get_hardware_info, set_seed, utc_timestamp


def _forward(model, waveform, metadata, device):
    rr = metadata.get("rr_features")
    waveform = waveform.to(device)
    if rr is not None:
        rr = rr.to(device)
        return model(waveform, rr_features=rr)
    return model(waveform)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--supplemental-config", default="configs/supplemental.yaml")
    args = parser.parse_args()

    context = load_supplemental_context(
        args.config, args.supplemental_config, require_g1=True, require_rr=True
    )
    read_supplemental_gate(context, "G2_capacity", expected_status="PASS")
    supplemental_cfg = context["supplemental_config"]
    g3_cfg = supplemental_cfg["g3"]
    samples_per_class = int(g3_cfg["samples_per_class"])
    maximum_epochs = int(g3_cfg["max_epochs"])
    learning_rate = float(g3_cfg["learning_rate"])
    target_accuracy = float(g3_cfg["target_accuracy"])
    consecutive_required = int(g3_cfg["consecutive_epochs"])
    if samples_per_class < 1 or maximum_epochs < 3 or not 0.0 < target_accuracy <= 1.0:
        raise ValueError("Invalid supplemental G3 configuration.")
    if consecutive_required < 3:
        raise ValueError("Supplemental G3 requires at least three consecutive success epochs.")

    window = float(supplemental_cfg["learning_rate_selection_window_seconds"])
    seed = int(supplemental_cfg.get("g3_seed", 71))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}

    for model_name in context["models"]:
        set_seed(seed)
        full_dataset = build_supplemental_dataset(
            context, model_name, "train", window
        )
        indices = balanced_indices(
            full_dataset.labels, samples_per_class=samples_per_class, seed=seed
        )
        subset = Subset(full_dataset, indices.tolist())
        loader = DataLoader(subset, batch_size=len(subset), shuffle=False)
        waveform, targets, metadata = next(iter(loader))
        targets = targets.to(device)
        rr = metadata.get("rr_features")
        if rr is not None:
            rr = rr.to(device)

        model = build_supplemental_model_for_context(context, model_name).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.0
        )
        criterion = torch.nn.CrossEntropyLoss()
        history = []
        consecutive = 0
        best_accuracy = 0.0
        start = time.perf_counter()

        for epoch in range(maximum_epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if rr is None:
                logits = model(waveform.to(device))
            else:
                logits = model(waveform.to(device), rr_features=rr)
            loss = criterion(logits.float(), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            model.eval()
            with torch.inference_mode():
                if rr is None:
                    predictions = model(waveform.to(device)).argmax(dim=-1)
                else:
                    predictions = model(waveform.to(device), rr_features=rr).argmax(dim=-1)
                accuracy = float((predictions == targets).float().mean().item())
            best_accuracy = max(best_accuracy, accuracy)
            history.append({
                "epoch": epoch + 1,
                "train_loss": float(loss.item()),
                "train_accuracy": accuracy,
            })
            consecutive = consecutive + 1 if accuracy >= target_accuracy else 0
            if consecutive >= consecutive_required:
                break

        elapsed = time.perf_counter() - start
        status = "PASS" if consecutive >= consecutive_required else "FAIL"
        results[model_name] = {
            "status": status,
            "model_name": str(model.model_name),
            "trainable_parameters": int(sum(
                parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad
            )),
            "input_mode": {
                "waveform": model_name != "rr_only",
                "rr_features": model_name != "multiscale_cnn",
                "waveform_loaded": model_name != "rr_only",
            },
            "context_behavior": (
                "context_invariant"
                if model_name in context["context_independent_models"]
                else "context_dependent"
            ),
            "train_records_only": sorted({
                int(value) for value in full_dataset.frame["record"].tolist()
            }),
            "validation_records_touched": False,
            "test_records_touched": False,
            "balanced_samples_per_class": samples_per_class,
            "balanced_sample_count": int(len(subset)),
            "class_counts": {
                name: int(samples_per_class) for name in context["primary_classes"]
            },
            "seed": seed,
            "learning_rate": learning_rate,
            "target_accuracy": target_accuracy,
            "consecutive_epochs_required": consecutive_required,
            "best_train_accuracy": best_accuracy,
            "epochs_run": len(history),
            "elapsed_seconds": elapsed,
            "history": history,
        }
        print(model_name, status, f"accuracy={best_accuracy:.4f}", f"seconds={elapsed:.1f}")
        del model, optimizer

    passed = all(item["status"] == "PASS" for item in results.values())
    report = {
        "status": "PASS" if passed else "FAIL",
        "timestamp": utc_timestamp(),
        "seed": seed,
        "window_seconds_for_waveform_controls": window,
        "samples_per_class": samples_per_class,
        "models": results,
        "device": get_hardware_info(),
        "validation_records_touched": False,
        "test_records_touched": False,
    }
    path = write_supplemental_gate(context, "G3_overfit", report)
    print({"status": report["status"], "gate": str(path)})
    if not passed:
        raise SystemExit("Supplemental G3 failed. Do not continue to timing or final runs.")


if __name__ == "__main__":
    main()
