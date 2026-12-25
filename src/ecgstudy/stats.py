"""Patient-clustered bootstrap and scaling-law estimation."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score

def _validate_cluster_inputs(y_true, predictions, groups):
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    groups = np.asarray(groups, dtype=str)
    if y_true.shape != predictions.shape or y_true.ndim != 1:
        raise ValueError("Targets and predictions must be equal one-dimensional arrays")
    if groups.shape != y_true.shape:
        raise ValueError("Group IDs must have one entry per observation")
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent patient groups are required")
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    return y_true, predictions, groups, unique_groups, indices

def bootstrap_metric_by_group(
    y_true, predictions, groups, labels=(0, 1, 2, 3),
    n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Bootstrap one metric by resampling patient clusters as intact groups."""
    y_true, predictions, _groups, unique_groups, indices = _validate_cluster_inputs(
        y_true, predictions, groups
    )
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")
    point = f1_score(y_true, predictions, labels=list(labels), average="macro", zero_division=0)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled])
        scores[iteration] = f1_score(
            y_true[selected], predictions[selected], labels=list(labels),
            average="macro", zero_division=0,
        )
    alpha = 1.0 - confidence
    low, high = np.quantile(scores, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": float(point), "ci_low": float(low), "ci_high": float(high),
        "n_groups": int(unique_groups.size), "n_resamples": int(n_resamples),
        "confidence": confidence,
    }

def cluster_bootstrap_paired_macro_f1(
    y_true, pred_a, pred_b, groups, labels=(0, 1, 2, 3),
    n_resamples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Paired bootstrap by independent patient groups, not individual beats."""
    y_true, pred_a, _groups, unique_groups, indices = _validate_cluster_inputs(
        y_true, pred_a, groups
    )
    pred_b = np.asarray(pred_b)
    if pred_b.shape != y_true.shape:
        raise ValueError("Both prediction arrays must match y_true")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")
    point_a = f1_score(y_true, pred_a, labels=list(labels), average="macro", zero_division=0)
    point_b = f1_score(y_true, pred_b, labels=list(labels), average="macro", zero_division=0)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled])
        score_a = f1_score(
            y_true[selected], pred_a[selected], labels=list(labels),
            average="macro", zero_division=0,
        )
        score_b = f1_score(
            y_true[selected], pred_b[selected], labels=list(labels),
            average="macro", zero_division=0,
        )
        differences[iteration] = score_a - score_b
    alpha = 1.0 - confidence
    low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate_a": float(point_a), "estimate_b": float(point_b),
        "difference": float(point_a - point_b), "ci_low": float(low), "ci_high": float(high),
        "n_groups": int(unique_groups.size), "n_resamples": int(n_resamples),
        "confidence": confidence,
    }



def cluster_bootstrap_seed_averaged_metric(
    y_true,
    predictions: dict,
    groups,
    labels=(0, 1, 2, 3),
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Patient cluster bootstrap of a macro metric averaged over matched seeds."""
    y_true = np.asarray(y_true)
    groups = np.asarray(groups, dtype=str)
    if y_true.ndim != 1 or groups.shape != y_true.shape:
        raise ValueError("Targets and patient groups must be equal one-dimensional arrays")
    if not predictions:
        raise ValueError("At least one seed prediction array is required")
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent patient groups are required")
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    aligned = {}
    for run_seed, prediction in predictions.items():
        value = np.asarray(prediction)
        if value.shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")
        aligned[run_seed] = value
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")

    seed_scores = {
        run_seed: f1_score(
            y_true, prediction, labels=list(labels),
            average="macro", zero_division=0,
        )
        for run_seed, prediction in aligned.items()
    }
    point = float(np.mean(list(seed_scores.values())))
    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled_groups])
        scores[iteration] = np.mean([
            f1_score(
                y_true[selected], prediction[selected],
                labels=list(labels), average="macro", zero_division=0,
            )
            for prediction in aligned.values()
        ])
    alpha = 1.0 - confidence
    low, high = np.quantile(scores, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_groups": int(unique_groups.size),
        "n_seeds": int(len(aligned)),
        "seed_ids": ",".join(str(int(value)) for value in sorted(aligned)),
        "n_resamples": int(n_resamples),
        "confidence": float(confidence),
        "interval_type": "patient cluster percentile bootstrap of seed averaged predictions",
        "seed_scores": {str(key): float(value) for key, value in seed_scores.items()},
    }


def cluster_bootstrap_seed_averaged_paired_macro_f1(
    y_true,
    predictions_a: dict,
    predictions_b: dict,
    groups,
    labels=(0, 1, 2, 3),
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired patient bootstrap of model F1 averaged across matched training seeds."""
    y_true = np.asarray(y_true)
    groups = np.asarray(groups, dtype=str)
    if y_true.ndim != 1 or groups.shape != y_true.shape:
        raise ValueError("Targets and patient groups must be equal one-dimensional arrays")
    if set(predictions_a) != set(predictions_b) or not predictions_a:
        raise ValueError("Both models must provide predictions for the same non-empty seed set")
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent patient groups are required")
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    seeds = sorted(predictions_a)
    pred_a, pred_b = {}, {}
    for run_seed in seeds:
        pred_a[run_seed] = np.asarray(predictions_a[run_seed])
        pred_b[run_seed] = np.asarray(predictions_b[run_seed])
        if pred_a[run_seed].shape != y_true.shape or pred_b[run_seed].shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")

    score_a = {
        run_seed: f1_score(
            y_true, pred_a[run_seed], labels=list(labels),
            average="macro", zero_division=0,
        )
        for run_seed in seeds
    }
    score_b = {
        run_seed: f1_score(
            y_true, pred_b[run_seed], labels=list(labels),
            average="macro", zero_division=0,
        )
        for run_seed in seeds
    }
    point_a = float(np.mean(list(score_a.values())))
    point_b = float(np.mean(list(score_b.values())))

    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled_groups])
        replicate_a = np.mean([
            f1_score(
                y_true[selected], pred_a[run_seed][selected],
                labels=list(labels), average="macro", zero_division=0,
            )
            for run_seed in seeds
        ])
        replicate_b = np.mean([
            f1_score(
                y_true[selected], pred_b[run_seed][selected],
                labels=list(labels), average="macro", zero_division=0,
            )
            for run_seed in seeds
        ])
        differences[iteration] = replicate_a - replicate_b

    alpha = 1.0 - confidence
    low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate_a": point_a,
        "estimate_b": point_b,
        "difference": point_a - point_b,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_groups": int(unique_groups.size),
        "n_seeds": int(len(seeds)),
        "seed_ids": ",".join(str(int(value)) for value in seeds),
        "n_resamples": int(n_resamples),
        "confidence": float(confidence),
        "interval_type": "patient cluster percentile bootstrap of seed averaged paired predictions",
    }



def cluster_bootstrap_seed_averaged_paired_accuracy(
    y_true,
    predictions_a: dict,
    predictions_b: dict,
    groups,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired cluster bootstrap for accuracy, averaged over matched training seeds."""
    y_true = np.asarray(y_true)
    groups = np.asarray(groups, dtype=str)
    if y_true.ndim != 1 or groups.shape != y_true.shape:
        raise ValueError("Targets and patient groups must be equal one-dimensional arrays")
    if set(predictions_a) != set(predictions_b) or not predictions_a:
        raise ValueError("Both models must provide predictions for the same non-empty seed set")
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent subject groups are required")
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    seeds = sorted(predictions_a)
    pred_a, pred_b = {}, {}
    for run_seed in seeds:
        pred_a[run_seed] = np.asarray(predictions_a[run_seed])
        pred_b[run_seed] = np.asarray(predictions_b[run_seed])
        if pred_a[run_seed].shape != y_true.shape or pred_b[run_seed].shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")
    point_a = float(np.mean([
        np.mean(pred_a[run_seed] == y_true) for run_seed in seeds
    ]))
    point_b = float(np.mean([
        np.mean(pred_b[run_seed] == y_true) for run_seed in seeds
    ]))
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled_groups])
        score_a = np.mean([
            np.mean(pred_a[run_seed][selected] == y_true[selected])
            for run_seed in seeds
        ])
        score_b = np.mean([
            np.mean(pred_b[run_seed][selected] == y_true[selected])
            for run_seed in seeds
        ])
        differences[iteration] = score_a - score_b
    alpha = 1.0 - confidence
    low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate_a": point_a,
        "estimate_b": point_b,
        "difference": point_a - point_b,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_groups": int(unique_groups.size),
        "n_seeds": int(len(seeds)),
        "n_resamples": int(n_resamples),
        "confidence": confidence,
    }



def cluster_bootstrap_seed_averaged_paired_accuracy_multiway(
    y_true,
    predictions_a: dict,
    predictions_b: dict,
    key_groups,
    filler_groups,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired dyadic patient node bootstrap averaged over matched model seeds."""
    y_true = np.asarray(y_true, dtype=np.int64)
    key_groups = np.asarray(key_groups, dtype=str)
    filler_groups = np.asarray(filler_groups, dtype=str)
    if (
        y_true.ndim != 1
        or key_groups.shape != y_true.shape
        or filler_groups.shape != y_true.shape
    ):
        raise ValueError("Targets and both patient group arrays must align")
    if set(predictions_a) != set(predictions_b) or not predictions_a:
        raise ValueError("Both models must have predictions for the same non-empty seed set")
    if np.any(key_groups == filler_groups):
        raise ValueError("KEY and filler subjects must be distinct for every probe sequence")
    key_values = np.unique(key_groups)
    filler_values = np.unique(filler_groups)
    if key_values.size < 2 or filler_values.size < 2:
        raise ValueError("At least two KEY and two filler donor patients are required")
    # Node bootstrap for dyadic examples. A physical patient may occur in
    # either role, so one multiplicity is shared across KEY and filler uses.
    all_subjects, combined_inverse = np.unique(
        np.concatenate([key_groups, filler_groups]), return_inverse=True
    )
    key_inverse = combined_inverse[:len(key_groups)]
    filler_inverse = combined_inverse[len(key_groups):]
    seeds = sorted(predictions_a)
    pred_a, pred_b = {}, {}
    for run_seed in seeds:
        pred_a[run_seed] = np.asarray(predictions_a[run_seed], dtype=np.int64)
        pred_b[run_seed] = np.asarray(predictions_b[run_seed], dtype=np.int64)
        if pred_a[run_seed].shape != y_true.shape or pred_b[run_seed].shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")

    point_a = float(np.mean([
        np.mean(pred_a[run_seed] == y_true) for run_seed in seeds
    ]))
    point_b = float(np.mean([
        np.mean(pred_b[run_seed] == y_true) for run_seed in seeds
    ]))
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=np.float64)
    correct_a = {
        run_seed: (pred_a[run_seed] == y_true).astype(np.float64)
        for run_seed in seeds
    }
    correct_b = {
        run_seed: (pred_b[run_seed] == y_true).astype(np.float64)
        for run_seed in seeds
    }
    for iteration in range(n_resamples):
        denominator = 0.0
        attempts = 0
        while denominator <= 0 and attempts < 100:
            sampled_subjects = rng.choice(
                all_subjects.size, size=all_subjects.size, replace=True
            )
            subject_counts = np.bincount(
                sampled_subjects, minlength=all_subjects.size
            ).astype(np.float64)
            weights = (
                subject_counts[key_inverse] * subject_counts[filler_inverse]
            )
            denominator = float(weights.sum())
            attempts += 1
        if denominator <= 0:
            raise RuntimeError(
                "Two way bootstrap repeatedly sampled no observed KEY/filler pairs."
            )
        score_a = np.mean([
            np.sum(weights * correct_a[run_seed]) / denominator
            for run_seed in seeds
        ])
        score_b = np.mean([
            np.sum(weights * correct_b[run_seed]) / denominator
            for run_seed in seeds
        ])
        differences[iteration] = score_a - score_b

    alpha = 1.0 - confidence
    low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate_a": point_a,
        "estimate_b": point_b,
        "difference": point_a - point_b,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_key_groups": int(np.unique(key_groups).size),
        "n_filler_groups": int(np.unique(filler_groups).size),
        "n_seeds": int(len(seeds)),
        "n_resamples": int(n_resamples),
        "confidence": confidence,
    }



def bootstrap_seed_averaged_accuracy_multiway(
    y_true,
    predictions: dict,
    key_groups,
    filler_groups,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Dyadic patient node bootstrap averaged over matched model seeds."""
    y_true = np.asarray(y_true, dtype=np.int64)
    key_groups = np.asarray(key_groups, dtype=str)
    filler_groups = np.asarray(filler_groups, dtype=str)
    if (
        y_true.ndim != 1
        or key_groups.shape != y_true.shape
        or filler_groups.shape != y_true.shape
    ):
        raise ValueError("Targets and both patient group arrays must align")
    if not predictions:
        raise ValueError("At least one seed prediction array is required")
    if np.any(key_groups == filler_groups):
        raise ValueError("KEY and filler subjects must be distinct for every sequence")
    key_values, filler_values = np.unique(key_groups), np.unique(filler_groups)
    if key_values.size < 2 or filler_values.size < 2:
        raise ValueError("At least two KEY and two filler donor patients are required")
    # One patient multiplicity is shared across both roles in this dyadic
    # design, preserving dependence when a patient is KEY in some rows and
    # filler donor in others.
    all_subjects, combined_inverse = np.unique(
        np.concatenate([key_groups, filler_groups]), return_inverse=True
    )
    key_inverse = combined_inverse[:len(key_groups)]
    filler_inverse = combined_inverse[len(key_groups):]
    aligned = {}
    for run_seed, prediction in predictions.items():
        value = np.asarray(prediction, dtype=np.int64)
        if value.shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")
        aligned[run_seed] = value
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")

    correct = {
        run_seed: (value == y_true).astype(np.float64)
        for run_seed, value in aligned.items()
    }
    estimate = float(np.mean([
        np.mean(value) for value in correct.values()
    ]))
    rng = np.random.default_rng(seed)
    scores = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        denominator = 0.0
        attempts = 0
        while denominator <= 0 and attempts < 100:
            sampled_subjects = rng.choice(
                all_subjects.size, size=all_subjects.size, replace=True
            )
            subject_counts = np.bincount(
                sampled_subjects, minlength=all_subjects.size
            ).astype(np.float64)
            weights = (
                subject_counts[key_inverse] * subject_counts[filler_inverse]
            )
            denominator = float(weights.sum())
            attempts += 1
        if denominator <= 0:
            raise RuntimeError("Two way bootstrap repeatedly sampled no observed subject pairs")
        scores[iteration] = np.mean([
            np.sum(weights * values) / denominator
            for values in correct.values()
        ])
    alpha = 1.0 - confidence
    low, high = np.quantile(scores, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": estimate,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_key_groups": int(key_values.size),
        "n_filler_groups": int(filler_values.size),
        "n_subjects_union": int(all_subjects.size),
        "n_seeds": int(len(aligned)),
        "n_resamples": int(n_resamples),
        "confidence": confidence,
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
        "slope": float(slope), "intercept": float(intercept), "r_squared": r_squared,
        "n_points": int(x.size), "fit_min": float(x.min()), "fit_max": float(x.max()),
    }


def verify_prediction_alignment(reference: dict, candidate: dict, context: str = "") -> None:
    """Validate that two prediction bundles refer to exactly the same beat rows."""
    fields = ("y_true", "y_pred", "subject_groups", "records", "samples")
    for bundle_name, bundle in (("reference", reference), ("candidate", candidate)):
        missing = set(fields) - set(bundle)
        if missing:
            raise ValueError(f"{bundle_name} prediction bundle is missing fields: {sorted(missing)}")
        target = np.asarray(bundle["y_true"])
        if target.ndim != 1:
            raise ValueError(f"{bundle_name} y_true must be one-dimensional: {context}")
        for field in fields[1:]:
            values = np.asarray(bundle[field])
            if values.ndim != 1 or values.shape != target.shape:
                raise ValueError(f"Invalid {bundle_name} {field} shape: {context}")
    for bundle_name, bundle in (("reference", reference), ("candidate", candidate)):
        records = np.asarray(bundle["records"])
        samples = np.asarray(bundle["samples"])
        subjects = np.asarray(bundle["subject_groups"]).astype(str)
        if records.dtype.kind not in "iu" or samples.dtype.kind not in "iu":
            raise ValueError(f"{bundle_name} record and sample IDs must be integers: {context}")
        if np.any(subjects == ""):
            raise ValueError(f"{bundle_name} contains blank subject IDs: {context}")
        identities = np.column_stack((records, samples))
        if np.unique(identities, axis=0).shape[0] != records.size:
            raise ValueError(f"{bundle_name} contains duplicate beat identities: {context}")
        for record in np.unique(records):
            if np.unique(subjects[records == record]).size != 1:
                raise ValueError(
                    f"{bundle_name} record {int(record)} maps to multiple subjects: {context}"
                )

    for field in ("records", "samples", "subject_groups", "y_true"):
        if not np.array_equal(np.asarray(reference[field]), np.asarray(candidate[field])):
            description = "Beat identities" if field in {"records", "samples"} else field
            raise ValueError(f"{description} are not aligned ({field}): {context}")


def cluster_seed_bootstrap_paired_macro_f1(
    y_true,
    predictions_a: dict,
    predictions_b: dict,
    groups,
    labels=(0, 1, 2, 3),
    n_resamples: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired crossed bootstrap over patient clusters and matched training seeds.

    Patient groups are sampled as intact clusters and seed IDs are sampled as
    paired blocks. Both models receive identical sampled patients and seeds.
    The interval is a sensitivity analysis over the observed finite seed set,
    not a replacement for additional independently trained seeds.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    groups = np.asarray(groups, dtype=str)
    if y_true.ndim != 1 or groups.shape != y_true.shape:
        raise ValueError("Targets and patient groups must be equal one-dimensional arrays")
    if set(predictions_a) != set(predictions_b) or not predictions_a:
        raise ValueError("Both models must provide predictions for the same non-empty seed set")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")

    seeds = sorted(predictions_a)
    pred_a, pred_b = {}, {}
    for run_seed in seeds:
        pred_a[run_seed] = np.asarray(predictions_a[run_seed], dtype=np.int64)
        pred_b[run_seed] = np.asarray(predictions_b[run_seed], dtype=np.int64)
        if pred_a[run_seed].shape != y_true.shape or pred_b[run_seed].shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")

    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent patient groups are required")
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    class_group_ids = {
        int(label): set(groups[y_true == label].tolist()) for label in labels
    }
    class_subject_support = {
        str(label): int(len(class_group_ids[int(label)])) for label in labels
    }

    point_a = float(np.mean([
        f1_score(y_true, pred_a[run_seed], labels=list(labels),
                 average="macro", zero_division=0)
        for run_seed in seeds
    ]))
    point_b = float(np.mean([
        f1_score(y_true, pred_b[run_seed], labels=list(labels),
                 average="macro", zero_division=0)
        for run_seed in seeds
    ]))

    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=np.float64)
    absent_counts = {str(label): 0 for label in labels}
    for iteration in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([group_indices[group] for group in sampled_groups])
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        sampled_group_set = set(sampled_groups.tolist())
        for label in labels:
            if not (sampled_group_set & class_group_ids[int(label)]):
                absent_counts[str(label)] += 1

        replicate_a = np.mean([
            f1_score(y_true[selected], pred_a[run_seed][selected],
                     labels=list(labels), average="macro", zero_division=0)
            for run_seed in sampled_seeds
        ])
        replicate_b = np.mean([
            f1_score(y_true[selected], pred_b[run_seed][selected],
                     labels=list(labels), average="macro", zero_division=0)
            for run_seed in sampled_seeds
        ])
        differences[iteration] = replicate_a - replicate_b

    alpha = 1.0 - confidence
    low, high = np.quantile(differences, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate_a": point_a,
        "estimate_b": point_b,
        "difference": point_a - point_b,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_groups": int(unique_groups.size),
        "n_seeds": int(len(seeds)),
        "n_resamples": int(n_resamples),
        "confidence": confidence,
        "class_subject_support": class_subject_support,
        "bootstrap_absent_class_fraction": {
            key: float(value / n_resamples) for key, value in absent_counts.items()
        },
        "interval_type": "paired crossed patient and training-seed percentile bootstrap",
    }


def cluster_seed_bootstrap_paired_accuracy_multiway(
    y_true,
    predictions_a: dict,
    predictions_b: dict,
    key_groups,
    filler_groups,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired crossed bootstrap over dyadic patient nodes and training seeds.

    A single patient multiplicity is shared across KEY and filler roles.
    Training seeds are resampled as paired blocks, so both models receive
    identical patient nodes and identical sampled seeds in every replicate.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    key_groups = np.asarray(key_groups, dtype=str)
    filler_groups = np.asarray(filler_groups, dtype=str)
    if (
        y_true.ndim != 1
        or key_groups.shape != y_true.shape
        or filler_groups.shape != y_true.shape
    ):
        raise ValueError("Targets and both patient group arrays must align")
    if set(predictions_a) != set(predictions_b) or not predictions_a:
        raise ValueError("Both models must have predictions for the same non-empty seed set")
    if np.any(key_groups == filler_groups):
        raise ValueError("KEY and filler subjects must be distinct for every probe sequence")
    if np.unique(key_groups).size < 2 or np.unique(filler_groups).size < 2:
        raise ValueError("At least two KEY and two filler donor patients are required")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between 0 and 1")

    seeds = sorted(predictions_a)
    pred_a, pred_b = {}, {}
    for run_seed in seeds:
        pred_a[run_seed] = np.asarray(predictions_a[run_seed], dtype=np.int64)
        pred_b[run_seed] = np.asarray(predictions_b[run_seed], dtype=np.int64)
        if pred_a[run_seed].shape != y_true.shape or pred_b[run_seed].shape != y_true.shape:
            raise ValueError(f"Prediction shape mismatch for seed {run_seed}")

    all_subjects, combined_inverse = np.unique(
        np.concatenate([key_groups, filler_groups]), return_inverse=True
    )
    key_inverse = combined_inverse[:len(key_groups)]
    filler_inverse = combined_inverse[len(key_groups):]
    correct_a = {
        run_seed: (pred_a[run_seed] == y_true).astype(np.float64)
        for run_seed in seeds
    }
    correct_b = {
        run_seed: (pred_b[run_seed] == y_true).astype(np.float64)
        for run_seed in seeds
    }
    point_a = float(np.mean([
        np.mean(correct_a[run_seed]) for run_seed in seeds
    ]))
    point_b = float(np.mean([
        np.mean(correct_b[run_seed]) for run_seed in seeds
    ]))

    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        denominator = 0.0
        weights = None
        for _attempt in range(100):
            sampled_subjects = rng.choice(
                all_subjects.size, size=all_subjects.size, replace=True
            )
            subject_counts = np.bincount(
                sampled_subjects, minlength=all_subjects.size
            ).astype(np.float64)
            candidate_weights = (
                subject_counts[key_inverse] * subject_counts[filler_inverse]
            )
            denominator = float(candidate_weights.sum())
            if denominator > 0:
                weights = candidate_weights
                break
        if weights is None or denominator <= 0:
            raise RuntimeError(
                "Two-way bootstrap repeatedly sampled no observed KEY/filler pairs."
            )

        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        score_a = np.mean([
            np.sum(weights * correct_a[run_seed]) / denominator
            for run_seed in sampled_seeds
        ])
        score_b = np.mean([
            np.sum(weights * correct_b[run_seed]) / denominator
            for run_seed in sampled_seeds
        ])
        differences[iteration] = score_a - score_b

    alpha = 1.0 - confidence
    low, high = np.quantile(
        differences, [alpha / 2.0, 1.0 - alpha / 2.0]
    )
    return {
        "estimate_a": point_a,
        "estimate_b": point_b,
        "difference": point_a - point_b,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_key_groups": int(np.unique(key_groups).size),
        "n_filler_groups": int(np.unique(filler_groups).size),
        "n_patient_nodes": int(all_subjects.size),
        "seed_ids": ",".join(str(int(value)) for value in seeds),
        "n_seeds": int(len(seeds)),
        "n_resamples": int(n_resamples),
        "confidence": float(confidence),
        "interval_type": "paired crossed dyadic-patient and training-seed percentile bootstrap",
    }


def cluster_seed_averaged_monotonic_gap(
    y_true,
    predictions_a_by_window: dict,
    predictions_b_by_window: dict,
    groups,
    windows,
    labels=(0, 1, 2, 3),
    n_resamples: int = 20000,
    confidence: float = 0.9916666666666667,
    seed: int = 0,
) -> dict:
    """Joint patient and seed bootstrap for monotonic paired model gaps across contexts.

    The same patient resample and matched seed resample is reused across every
    window and both models, preserving dependence in adjacent context contrasts.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    groups = np.asarray(groups, dtype=str)
    ordered_windows = tuple(float(value) for value in windows)
    if (
        y_true.ndim != 1 or groups.shape != y_true.shape
        or len(ordered_windows) < 2
        or tuple(sorted(set(ordered_windows))) != ordered_windows
    ):
        raise ValueError("Trend inputs need aligned targets, groups and ordered unique windows.")
    if set(predictions_a_by_window) != set(ordered_windows) or set(
        predictions_b_by_window
    ) != set(ordered_windows):
        raise ValueError("Both models must provide predictions for every registered window.")

    seed_sets = []
    aligned_a, aligned_b = {}, {}
    for window in ordered_windows:
        a, b = predictions_a_by_window[window], predictions_b_by_window[window]
        if not a or set(a) != set(b):
            raise ValueError(f"Both models must use the same complete training seed set at every window; mismatch at {window:g}s.")
        seed_sets.append(set(a))
        aligned_a[window], aligned_b[window] = {}, {}
        for run_seed in a:
            pa = np.asarray(a[run_seed], dtype=np.int64)
            pb = np.asarray(b[run_seed], dtype=np.int64)
            if pa.shape != y_true.shape or pb.shape != y_true.shape:
                raise ValueError(f"Prediction shape mismatch at {window:g}s for seed {run_seed}.")
            aligned_a[window][int(run_seed)] = pa
            aligned_b[window][int(run_seed)] = pb
    if any(values != seed_sets[0] for values in seed_sets[1:]):
        raise ValueError("The same complete training seed set is required at every window.")
    seeds = tuple(sorted(int(value) for value in seed_sets[0]))
    if len(seeds) < 2:
        raise ValueError("At least two matched training seeds are required.")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Require positive resamples and confidence strictly between zero and one.")

    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError("At least two independent patient groups are required.")
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}

    def calculate_gaps(selected, sampled_seeds):
        gaps = []
        for window in ordered_windows:
            score_a = np.mean([
                f1_score(
                    y_true[selected], aligned_a[window][run_seed][selected],
                    labels=list(labels), average="macro", zero_division=0,
                )
                for run_seed in sampled_seeds
            ])
            score_b = np.mean([
                f1_score(
                    y_true[selected], aligned_b[window][run_seed][selected],
                    labels=list(labels), average="macro", zero_division=0,
                )
                for run_seed in sampled_seeds
            ])
            gaps.append(float(score_a - score_b))
        return np.asarray(gaps, dtype=np.float64)

    point_gaps = calculate_gaps(np.arange(len(y_true), dtype=np.int64), seeds)
    point_adjacent = np.diff(point_gaps)
    rng = np.random.default_rng(seed)
    gap_samples = np.empty((n_resamples, len(ordered_windows)), dtype=np.float64)
    adjacent_samples = np.empty((n_resamples, len(ordered_windows) - 1), dtype=np.float64)
    minimum_adjacent = np.empty(n_resamples, dtype=np.float64)
    for iteration in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        selected = np.concatenate([indices[group] for group in sampled_groups])
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        gaps = calculate_gaps(selected, sampled_seeds)
        adjacent = np.diff(gaps)
        gap_samples[iteration] = gaps
        adjacent_samples[iteration] = adjacent
        minimum_adjacent[iteration] = float(np.min(adjacent))

    alpha = 1.0 - confidence
    quantiles = [alpha / 2.0, 1.0 - alpha / 2.0]
    gap_bounds = np.quantile(gap_samples, quantiles, axis=0)
    adjacent_bounds = np.quantile(adjacent_samples, quantiles, axis=0)
    trend_bounds = np.quantile(minimum_adjacent, quantiles)
    return {
        "windows_seconds": list(ordered_windows),
        "window_gaps": point_gaps.tolist(),
        "window_gap_ci_low": gap_bounds[0].astype(float).tolist(),
        "window_gap_ci_high": gap_bounds[1].astype(float).tolist(),
        "adjacent_differences": point_adjacent.tolist(),
        "adjacent_ci_low": adjacent_bounds[0].astype(float).tolist(),
        "adjacent_ci_high": adjacent_bounds[1].astype(float).tolist(),
        "minimum_adjacent_difference": float(np.min(point_adjacent)),
        "minimum_adjacent_ci_low": float(trend_bounds[0]),
        "minimum_adjacent_ci_high": float(trend_bounds[1]),
        "n_groups": int(unique_groups.size),
        "n_seeds": int(len(seeds)),
        "seed_ids": ",".join(str(value) for value in seeds),
        "n_resamples": int(n_resamples),
        "confidence": float(confidence),
        "interval_type": "joint paired crossed patient and training seed percentile bootstrap of adjacent context gap differences",
    }
