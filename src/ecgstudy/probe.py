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
    y_true, y_pred = [], []
    for x, y, metadata in loader:
        x = x.to(device)
        center = metadata["center_sample"].to(device)
        logits = model(x, center_sample=center)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_test": len(y_true),
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_pred": np.asarray(y_pred, dtype=np.int64),
    }

def bootstrap_accuracy_interval(
    y_true, y_pred, n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("Expected equal one-dimensional label and prediction arrays")
    if len(y_true) == 0:
        raise ValueError("Cannot bootstrap an empty probe result")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        selected = rng.integers(0, n, size=n)
        scores[i] = np.mean(y_true[selected] == y_pred[selected])
    alpha = 1.0 - confidence
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
