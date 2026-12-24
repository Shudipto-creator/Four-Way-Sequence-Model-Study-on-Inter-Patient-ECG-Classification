"""Checkpoint evaluation and prediction export."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ecgstudy.data.labels import AAMI_CLASSES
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
        x, y = batch[0], batch[1]
        metadata = batch[2] if len(batch) > 2 else {}
        center = metadata.get("center_sample") if isinstance(metadata, dict) else None
        x = x.to(device, non_blocking=True)
        if center is not None:
            center = center.to(device, non_blocking=True)
        logits = model(x, center_sample=center)
        prob = torch.softmax(logits.float(), dim=-1)
        targets.append(y.cpu().numpy())
        predictions.append(prob.argmax(dim=-1).cpu().numpy())
        probabilities.append(prob.cpu().numpy())
        if isinstance(metadata, dict):
            if "record" in metadata:
                records.extend(np.asarray(metadata["record"]).tolist())
            if "subject_group" in metadata:
                groups.extend([str(value) for value in metadata["subject_group"]])
            if "sample" in metadata:
                samples.extend(np.asarray(metadata["sample"]).tolist())
    return {
        "y_true": np.concatenate(targets),
        "y_pred": np.concatenate(predictions),
        "probabilities": np.concatenate(probabilities),
        "records": np.asarray(records, dtype=np.int64),
        "subject_groups": np.asarray(groups, dtype=str),
        "samples": np.asarray(samples, dtype=np.int64),
    }

def _class_names_for_loader(loader) -> tuple[str, ...]:
    """Use the label space actually emitted by the dataset, including filtered tasks."""
    dataset = getattr(loader, "dataset", None)
    visited = set()
    while dataset is not None and id(dataset) not in visited:
        visited.add(id(dataset))
        names = getattr(dataset, "class_names", None)
        if names is not None:
            return tuple(names)
        dataset = getattr(dataset, "dataset", None)
    return AAMI_CLASSES


def evaluate_classifier(model, loader, device: str | torch.device = "auto") -> tuple[dict, dict]:
    outputs = predict_classifier(model, loader, device)
    metrics = multiclass_metrics(
        outputs["y_true"], outputs["y_pred"],
        class_names=_class_names_for_loader(loader),
    )
    return metrics, outputs

def save_predictions(path: str | Path, outputs: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target, y_true=outputs["y_true"], y_pred=outputs["y_pred"],
        probabilities=outputs["probabilities"], records=outputs["records"],
        subject_groups=outputs["subject_groups"], samples=outputs["samples"],
    )
