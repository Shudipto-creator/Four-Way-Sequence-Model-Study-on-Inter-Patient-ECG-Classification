"""Checkpoint evaluation and prediction export."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ecgstudy.data.labels import AAMI_CLASSES
from ecgstudy.metrics import multiclass_metrics


def _metadata_array(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@torch.no_grad()
def predict_classifier(
    model,
    loader,
    device: str | torch.device = "auto",
    require_beat_identity: bool = False,
) -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model.to(device).eval()
    targets, predictions, probabilities = [], [], []
    records, groups, samples = [], [], []
    identity_fields = ("record", "sample", "subject_group")

    for batch_index, batch in enumerate(loader):
        x, y = batch[0], batch[1]
        metadata = batch[2] if len(batch) > 2 else {}
        if require_beat_identity:
            if not isinstance(metadata, dict):
                raise ValueError(f"Batch {batch_index} lacks required beat identity metadata.")
            missing = set(identity_fields) - set(metadata)
            if missing:
                raise ValueError(
                    f"Batch {batch_index} is missing beat identity fields: {sorted(missing)}"
                )
            batch_size = int(y.shape[0])
            identity = {}
            for field in identity_fields:
                values = _metadata_array(metadata[field])
                if values.ndim != 1 or values.shape[0] != batch_size:
                    raise ValueError(
                        f"Batch {batch_index} metadata field {field!r} has shape "
                        f"{values.shape}, expected ({batch_size},)."
                    )
                identity[field] = values
            if identity["record"].dtype.kind not in "iu":
                raise ValueError("Beat record identifiers must be integers.")
            if identity["sample"].dtype.kind not in "iu":
                raise ValueError("Beat sample identifiers must be integers.")
            subject_ids = identity["subject_group"].astype(str)
            if np.any(subject_ids == ""):
                raise ValueError("Beat subject identifiers must not be blank.")
            records.extend(identity["record"].tolist())
            samples.extend(identity["sample"].tolist())
            groups.extend(subject_ids.tolist())
        elif isinstance(metadata, dict):
            if "record" in metadata:
                records.extend(_metadata_array(metadata["record"]).tolist())
            if "subject_group" in metadata:
                groups.extend(_metadata_array(metadata["subject_group"]).astype(str).tolist())
            if "sample" in metadata:
                samples.extend(_metadata_array(metadata["sample"]).tolist())

        center = metadata.get("center_sample") if isinstance(metadata, dict) else None
        rr_features = metadata.get("rr_features") if isinstance(metadata, dict) else None
        x = x.to(device, non_blocking=True)
        if center is not None:
            center = center.to(device, non_blocking=True)
        if rr_features is not None:
            rr_features = rr_features.to(device, non_blocking=True)
            logits = model(x, center_sample=center, rr_features=rr_features)
        else:
            logits = model(x, center_sample=center)
        prob = torch.softmax(logits.float(), dim=-1)
        targets.append(y.cpu().numpy())
        predictions.append(prob.argmax(dim=-1).cpu().numpy())
        probabilities.append(prob.cpu().numpy())

    outputs = {
        "y_true": np.concatenate(targets),
        "y_pred": np.concatenate(predictions),
        "probabilities": np.concatenate(probabilities),
        "records": np.asarray(records, dtype=np.int64),
        "subject_groups": np.asarray(groups, dtype=str),
        "samples": np.asarray(samples, dtype=np.int64),
    }
    if require_beat_identity:
        n = outputs["y_true"].size
        try:
            expected_count = len(loader.dataset)
        except (AttributeError, TypeError) as exc:
            raise ValueError(
                "Beat identity evaluation requires a sized map-style dataset."
            ) from exc
        if n != expected_count:
            raise ValueError(
                f"Evaluation produced {n} beat rows, but the test dataset contains "
                f"{expected_count}; partial test evaluation is not allowed."
            )
        for key in ("records", "samples", "subject_groups"):
            if outputs[key].shape != (n,):
                raise ValueError(
                    f"Collected beat identity field {key!r} has shape "
                    f"{outputs[key].shape}, expected ({n},)."
                )
        identities = np.column_stack((outputs["records"], outputs["samples"]))
        if np.unique(identities, axis=0).shape[0] != n:
            raise ValueError("Evaluation dataset contains duplicate record and sample beat identities.")
        for record in np.unique(outputs["records"]):
            if np.unique(outputs["subject_groups"][outputs["records"] == record]).size != 1:
                raise ValueError(
                    f"Record {int(record)} maps to multiple patient identifiers during evaluation."
                )
    return outputs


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


def evaluate_classifier(
    model,
    loader,
    device: str | torch.device = "auto",
    require_beat_identity: bool = False,
) -> tuple[dict, dict]:
    outputs = predict_classifier(
        model, loader, device, require_beat_identity=require_beat_identity
    )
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
