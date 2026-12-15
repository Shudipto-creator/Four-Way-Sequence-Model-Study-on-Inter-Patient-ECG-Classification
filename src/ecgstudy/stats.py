"""Patient-clustered bootstrap and scaling-law estimation."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score

def cluster_bootstrap_paired_macro_f1(
    y_true, pred_a, pred_b, groups, labels=(0, 1, 2, 3),
    n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Paired bootstrap by independent patient groups, not by individual beats."""
    y_true = np.asarray(y_true)
    pred_a, pred_b = np.asarray(pred_a), np.asarray(pred_b)
    groups = np.asarray(groups, dtype=str)
    if not (y_true.shape == pred_a.shape == pred_b.shape == groups.shape):
        raise ValueError("Targets, predictions, and group IDs must have identical shapes")
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent patient groups are required")
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    point_a = f1_score(y_true, pred_a, labels=list(labels), average="macro", zero_division=0)
    point_b = f1_score(y_true, pred_b, labels=list(labels), average="macro", zero_division=0)
    for iteration in range(n_resamples):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled])
        score_a = f1_score(
            y_true[selected], pred_a[selected], labels=list(labels),
            average="macro", zero_division=0
        )
        score_b = f1_score(
            y_true[selected], pred_b[selected], labels=list(labels),
            average="macro", zero_division=0
        )
        diffs[iteration] = score_a - score_b
    alpha = 1.0 - confidence
    low, high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate_a": float(point_a), "estimate_b": float(point_b),
        "difference": float(point_a - point_b), "ci_low": float(low),
        "ci_high": float(high), "n_groups": int(unique_groups.size),
        "n_resamples": int(n_resamples), "confidence": confidence,
    }

def bootstrap_metric_by_group(
    y_true, predictions, groups, labels=(0, 1, 2, 3),
    n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Bootstrap a single macro-F1 metric over patient clusters."""
    zeros = np.asarray(predictions)
    paired = cluster_bootstrap_paired_macro_f1(
        y_true, zeros, zeros, groups, labels, n_resamples, confidence, seed
    )
    return {
        "estimate": paired["estimate_a"], "ci_low": paired["ci_low"],
        "ci_high": paired["ci_high"], "n_groups": paired["n_groups"],
    }

def fit_loglog_slope(lengths, measurements) -> dict:
    """Fit log(y) = slope * log(x) + intercept using positive finite observations."""
    x = np.asarray(lengths, dtype=np.float64)
    y = np.asarray(measurements, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[valid], y[valid]
    if x.size < 2:
        raise ValueError("At least two positive, finite observations are required")
    slope, intercept = np.polyfit(np.log(x), np.log(y), deg=1)
    fitted = slope * np.log(x) + intercept
    residual = np.log(y) - fitted
    ss_total = np.sum((np.log(y) - np.mean(np.log(y))) ** 2)
    r_squared = 1.0 - float(np.sum(residual**2) / ss_total) if ss_total > 0 else float("nan")
    return {
        "slope": float(slope), "intercept": float(intercept),
        "r_squared": r_squared, "n_points": int(x.size),
        "fit_min": float(x.min()), "fit_max": float(x.max()),
    }
