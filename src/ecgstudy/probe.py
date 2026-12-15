"""Evaluation helpers for the synthetic exact-recall probe."""
from __future__ import annotations
import numpy as np
import torch
from sklearn.metrics import accuracy_score

@torch.no_grad()
def evaluate_probe(model, loader, device: str | torch.device = "auto") -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model.to(device).eval()
    y_true, y_pred, subject_groups, key_records, key_samples = [], [], [], [], []
    for x, y, metadata in loader:
        x = x.to(device)
        center = metadata["center_sample"].to(device)
        logits = model(x, center_sample=center)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        subject_groups.extend([str(value) for value in metadata["key_subject_group"]])
        key_records.extend(metadata["key_record"].cpu().numpy().astype(int).tolist())
        key_samples.extend(metadata["key_sample"].cpu().numpy().astype(int).tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_test": len(y_true),
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_pred": np.asarray(y_pred, dtype=np.int64),
        "subject_groups": np.asarray(subject_groups, dtype=str),
        "key_records": np.asarray(key_records, dtype=np.int64),
        "key_samples": np.asarray(key_samples, dtype=np.int64),
    }

def bootstrap_accuracy_interval(
    y_true, y_pred, groups=None, n_resamples: int = 2000,
    confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Bootstrap accuracy by independent subject groups when group IDs are supplied."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("Expected equal one-dimensional label and prediction arrays")
    if len(y_true) == 0:
        raise ValueError("Cannot bootstrap an empty probe result")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=np.float64)
    if groups is None:
        units = np.arange(len(y_true))
        indices = {unit: np.asarray([unit]) for unit in units}
    else:
        groups = np.asarray(groups, dtype=str)
        if groups.shape != y_true.shape:
            raise ValueError("groups must contain one entry per probe example")
        units = np.unique(groups)
        if units.size < 2:
            raise ValueError("At least two independent subject groups are required")
        indices = {unit: np.flatnonzero(groups == unit) for unit in units}
    for i in range(n_resamples):
        sampled = rng.choice(units, size=len(units), replace=True)
        selected = np.concatenate([indices[unit] for unit in sampled])
        scores[i] = np.mean(y_true[selected] == y_pred[selected])
    alpha = 1.0 - confidence
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
