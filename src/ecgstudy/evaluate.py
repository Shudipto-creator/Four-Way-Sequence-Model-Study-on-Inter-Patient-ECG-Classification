"""Checkpoint evaluation and prediction export."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ecgstudy.metrics import multiclass_metrics

@torch.no_grad()
def predict_classifier(model, loader, device: str | torch.device = "auto") -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model.to(device).eval()
    targets, predictions, probabilities = [], [], []
    records, groups, samples = [], [], []
    for batch in loader:
        x, y, metadata = batch
        x = x.to(device, non_blocking=True)
        logits = model(x)
        prob = torch.softmax(logits.float(), dim=-1)
        targets.append(y.numpy())
        predictions.append(prob.argmax(dim=-1).cpu().numpy())
        probabilities.append(prob.cpu().numpy())
        if isinstance(metadata, dict):
            records.extend(np.asarray(metadata["record"]).tolist())
            groups.extend([str(x) for x in metadata["subject_group"]])
            samples.extend(np.asarray(metadata["sample"]).tolist())
    return {
        "y_true": np.concatenate(targets),
        "y_pred": np.concatenate(predictions),
        "probabilities": np.concatenate(probabilities),
        "records": np.asarray(records, dtype=np.int64),
        "subject_groups": np.asarray(groups, dtype=str),
        "samples": np.asarray(samples, dtype=np.int64),
    }

def evaluate_classifier(model, loader, device: str | torch.device = "auto") -> tuple[dict, dict]:
    outputs = predict_classifier(model, loader, device)
    metrics = multiclass_metrics(outputs["y_true"], outputs["y_pred"])
    return metrics, outputs

def save_predictions(path: str | Path, outputs: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        y_true=outputs["y_true"], y_pred=outputs["y_pred"],
        probabilities=outputs["probabilities"], records=outputs["records"],
        subject_groups=outputs["subject_groups"], samples=outputs["samples"],
    )
