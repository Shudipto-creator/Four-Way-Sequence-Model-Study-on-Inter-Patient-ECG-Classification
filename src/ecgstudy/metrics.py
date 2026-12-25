"""Clinically relevant multiclass and multilabel metrics."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
)
from ecgstudy.data.labels import AAMI_CLASSES, AAMI_MACRO_CLASSES, PTBXL_SUPERCLASSES

def multiclass_metrics(
    y_true, y_pred, class_names=AAMI_CLASSES, q_minimum_support: int = 20
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length")
    class_names = tuple(class_names)
    if not class_names or len(class_names) != len(set(class_names)):
        raise ValueError("class_names must be a non-empty sequence of unique labels")
    if np.any(y_true < 0) or np.any(y_true >= len(class_names)):
        raise ValueError("y_true contains a class index outside class_names")
    if np.any(y_pred < 0) or np.any(y_pred >= len(class_names)):
        raise ValueError("y_pred contains a class index outside class_names")
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_indices = [class_names.index(name) for name in AAMI_MACRO_CLASSES if name in class_names]
    valid_five = (
        class_names == AAMI_CLASSES
        and support[class_names.index("Q")] >= q_minimum_support
    )
    return {
        "macro_f1_4": float(np.mean(f1[macro_indices])),
        "macro_f1_5": float(np.mean(f1[:5])) if valid_five else float("nan"),
        "precision": {name: float(precision[i]) for i, name in enumerate(class_names)},
        "recall": {name: float(recall[i]) for i, name in enumerate(class_names)},
        "f1": {name: float(f1[i]) for i, name in enumerate(class_names)},
        "support": {name: int(support[i]) for i, name in enumerate(class_names)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "n_samples": int(y_true.size),
    }

def select_f1_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Select one multilabel threshold per class using validation data only."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 2 or probabilities.shape != y_true.shape:
        raise ValueError("Expected equal [samples, classes] arrays")
    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float64)
    for class_index in range(y_true.shape[1]):
        column = probabilities[:, class_index]
        candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], column)))
        best_score, best_threshold = -1.0, 0.5
        for threshold in candidates:
            prediction = column >= threshold
            score = f1_score(y_true[:, class_index], prediction, zero_division=0)
            if score > best_score or (score == best_score and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
                best_score, best_threshold = float(score), float(threshold)
        thresholds[class_index] = best_threshold
    return thresholds

def multilabel_metrics(y_true, probabilities, thresholds=None) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 2 or probabilities.shape != y_true.shape:
        raise ValueError("Expected equal [samples, classes] arrays")
    if thresholds is None:
        thresholds = np.full(y_true.shape[1], 0.5)
    prediction = probabilities >= np.asarray(thresholds).reshape(1, -1)
    auroc = {}
    for i, name in enumerate(PTBXL_SUPERCLASSES):
        if np.unique(y_true[:, i]).size < 2:
            auroc[name] = float("nan")
        else:
            auroc[name] = float(roc_auc_score(y_true[:, i], probabilities[:, i]))
    f1 = {
        name: float(f1_score(y_true[:, i], prediction[:, i], zero_division=0))
        for i, name in enumerate(PTBXL_SUPERCLASSES)
    }
    return {
        "macro_auroc": float(np.nanmean(list(auroc.values()))),
        "macro_f1": float(np.mean(list(f1.values()))),
        "auroc": auroc,
        "f1": f1,
        "thresholds": np.asarray(thresholds, dtype=float),
    }
