"""Reference-annotation RR features for explicitly offline diagnostic controls.

Only record IDs and beat sample positions are read. Annotation symbols and class
labels are intentionally ignored. The following RR feature uses future beat
timing and is therefore annotation assisted and non-causal.
"""
from __future__ import annotations

import numpy as np


RR_VALUE_NAMES = (
    "rr_previous_seconds",
    "rr_following_seconds",
    "rr_history_median_seconds",
    "rr_previous_over_history_median",
    "rr_following_over_history_median",
    "rr_previous_over_following",
)
RR_MASK_NAMES = (
    "has_previous_beat",
    "has_following_beat",
    "has_rr_history",
)
RR_FEATURE_NAMES = RR_VALUE_NAMES + RR_MASK_NAMES
RR_VALUE_VALIDITY_MASKS = (
    0,
    1,
    2,
    (0, 2),
    (1, 2),
    (0, 1),
)


def _integer_vector(values, field: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{field} must be a non-empty one-dimensional array.")
    if array.dtype.kind not in "iu":
        if array.dtype.kind not in "f" or not np.isfinite(array).all():
            raise ValueError(f"{field} must contain finite integer values.")
        if not np.equal(array, np.floor(array)).all():
            raise ValueError(f"{field} must contain integer values.")
    result = array.astype(np.int64, copy=False)
    if np.any(result < 0):
        raise ValueError(f"{field} must be non-negative.")
    return result


def _record_sample_arrays(frame, name: str) -> dict[int, np.ndarray]:
    if not hasattr(frame, "columns") or not {"record", "sample"}.issubset(frame.columns):
        raise ValueError(f"{name} must provide record and sample columns.")
    records = _integer_vector(frame["record"].to_numpy(), f"{name}.record")
    samples = _integer_vector(frame["sample"].to_numpy(), f"{name}.sample")
    grouped: dict[int, np.ndarray] = {}
    for record in np.unique(records):
        values = np.sort(samples[records == record])
        if values.size == 0:
            raise ValueError(f"{name} contains an empty record group.")
        if np.any(np.diff(values) <= 0):
            raise ValueError(
                f"{name} contains duplicate or non-increasing beat sample positions "
                f"for record {int(record)}."
            )
        grouped[int(record)] = values
    return grouped


def derive_rr_features(
    annotation_index,
    target_index,
    sampling_rate_hz: float = 360.0,
    history_beats: int = 5,
) -> np.ndarray:
    """Build six RR values and three missingness masks aligned to target rows.

    annotation_index supplies all AAMI beat timestamps, including Q beats.
    Its label and symbol columns are never accessed. target_index supplies only
    the record and sample identities of examples receiving features.

    The following RR interval is intentionally included as an oracle timing
    control. It uses a future reference annotation, so this function does not
    produce causal or deployable real-time features.
    """
    sampling_rate = float(sampling_rate_hz)
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate_hz must be finite and positive.")
    if (
        isinstance(history_beats, bool)
        or int(history_beats) != history_beats
        or history_beats < 1
    ):
        raise ValueError("history_beats must be a positive integer.")

    all_samples = _record_sample_arrays(annotation_index, "annotation_index")
    if not hasattr(target_index, "columns") or not {"record", "sample"}.issubset(target_index.columns):
        raise ValueError("target_index must provide record and sample columns.")
    target_records = _integer_vector(target_index["record"].to_numpy(), "target_index.record")
    target_samples = _integer_vector(target_index["sample"].to_numpy(), "target_index.sample")
    target_pairs = np.column_stack((target_records, target_samples))
    if np.unique(target_pairs, axis=0).shape[0] != target_pairs.shape[0]:
        raise ValueError("target_index contains duplicate record and sample identities.")

    output = np.zeros((target_pairs.shape[0], len(RR_FEATURE_NAMES)), dtype=np.float64)
    target_positions_by_record: dict[int, np.ndarray] = {}
    annotation_positions_by_record: dict[int, np.ndarray] = {}

    for record in np.unique(target_records):
        if int(record) not in all_samples:
            raise ValueError(
                f"Target record {int(record)} is absent from annotation_index."
            )
        target_rows = np.flatnonzero(target_records == record)
        record_samples = all_samples[int(record)]
        positions = np.searchsorted(record_samples, target_samples[target_rows])
        valid = positions < record_samples.size
        valid &= (
            record_samples[np.minimum(positions, record_samples.size - 1)]
            == target_samples[target_rows]
        )
        if not valid.all():
            missing = target_samples[target_rows[~valid]].tolist()
            raise ValueError(
                f"Target beat samples {missing[:5]} are absent from annotation_index "
                f"for record {int(record)}."
            )
        target_positions_by_record[int(record)] = target_rows
        annotation_positions_by_record[int(record)] = positions

    for record, target_rows in target_positions_by_record.items():
        record_samples = all_samples[record]
        annotation_positions = annotation_positions_by_record[record]
        for output_row, beat_position in zip(target_rows, annotation_positions):
            previous_exists = beat_position > 0
            following_exists = beat_position + 1 < record_samples.size
            history_start = max(0, int(beat_position) - int(history_beats))
            historical_intervals = np.diff(
                record_samples[history_start : int(beat_position) + 1]
            ).astype(np.float64) / sampling_rate
            history_exists = historical_intervals.size > 0

            previous_rr = (
                float(record_samples[beat_position] - record_samples[beat_position - 1])
                / sampling_rate
                if previous_exists else 0.0
            )
            following_rr = (
                float(record_samples[beat_position + 1] - record_samples[beat_position])
                / sampling_rate
                if following_exists else 0.0
            )
            history_median = (
                float(np.median(historical_intervals)) if history_exists else 0.0
            )

            values = output[output_row]
            values[0] = previous_rr
            values[1] = following_rr
            values[2] = history_median
            if previous_exists and history_exists and history_median > 0:
                values[3] = previous_rr / history_median
            if following_exists and history_exists and history_median > 0:
                values[4] = following_rr / history_median
            if previous_exists and following_exists and following_rr > 0:
                values[5] = previous_rr / following_rr
            values[6] = float(previous_exists)
            values[7] = float(following_exists)
            values[8] = float(history_exists)

    if not np.isfinite(output).all():
        raise RuntimeError("RR feature generation produced non-finite values.")
    return output.astype(np.float32)


class RRFeatureStandardizer:
    """Fit robust RR scaling on training beats only, preserving missingness masks."""

    def __init__(self):
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_fit_rows_: int | None = None

    @staticmethod
    def _validate(features) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if (
            values.ndim != 2
            or values.shape[1] != len(RR_FEATURE_NAMES)
            or values.shape[0] == 0
        ):
            raise ValueError(
                f"RR features must have shape (n, {len(RR_FEATURE_NAMES)}) with n positive."
            )
        if not np.isfinite(values).all():
            raise ValueError("RR features must be finite; use masks rather than NaN values.")
        masks = values[:, len(RR_VALUE_NAMES) :]
        if not np.isin(masks, (0.0, 1.0)).all():
            raise ValueError("RR missingness masks must contain only zero or one.")
        return values

    def fit(self, training_features):
        values = self._validate(training_features)
        center = np.zeros(len(RR_VALUE_NAMES), dtype=np.float64)
        scale = np.ones(len(RR_VALUE_NAMES), dtype=np.float64)
        masks = values[:, len(RR_VALUE_NAMES) :]

        for feature_index, validity_rule in enumerate(RR_VALUE_VALIDITY_MASKS):
            if isinstance(validity_rule, tuple):
                valid = np.logical_and.reduce(
                    [masks[:, mask_index] == 1 for mask_index in validity_rule]
                )
            else:
                valid = masks[:, validity_rule] == 1
            observed = values[valid, feature_index]
            if observed.size == 0:
                continue
            q25, median, q75 = np.quantile(observed, [0.25, 0.5, 0.75])
            spread = float(q75 - q25)
            center[feature_index] = float(median)
            scale[feature_index] = spread if spread > 1e-8 else 1.0

        self.center_ = center
        self.scale_ = scale
        self.n_fit_rows_ = int(values.shape[0])
        return self

    def transform(self, features) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RRFeatureStandardizer must be fitted on training data first.")
        values = self._validate(features).copy()
        masks = values[:, len(RR_VALUE_NAMES) :]

        for feature_index, validity_rule in enumerate(RR_VALUE_VALIDITY_MASKS):
            if isinstance(validity_rule, tuple):
                valid = np.logical_and.reduce(
                    [masks[:, mask_index] == 1 for mask_index in validity_rule]
                )
            else:
                valid = masks[:, validity_rule] == 1
            raw_values = values[:, feature_index].copy()
            values[:, feature_index] = 0.0
            values[valid, feature_index] = (
                raw_values[valid] - self.center_[feature_index]
            ) / self.scale_[feature_index]

        return values.astype(np.float32)

    def fit_transform(self, training_features) -> np.ndarray:
        return self.fit(training_features).transform(training_features)

    @classmethod
    def from_dict(cls, payload: dict) -> "RRFeatureStandardizer":
        if not isinstance(payload, dict):
            raise ValueError("RR scaler payload must be a mapping.")
        if tuple(payload.get("feature_names", ())) != RR_FEATURE_NAMES:
            raise ValueError("RR scaler feature schema does not match the current implementation.")
        center = np.asarray(payload.get("center"), dtype=np.float64)
        scale = np.asarray(payload.get("scale"), dtype=np.float64)
        fit_rows = payload.get("fit_rows")
        if (
            center.shape != (len(RR_VALUE_NAMES),)
            or scale.shape != (len(RR_VALUE_NAMES),)
            or not np.isfinite(center).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
            or isinstance(fit_rows, bool)
            or not isinstance(fit_rows, int)
            or fit_rows < 1
            or payload.get("scaling") != "training_only_median_iqr"
        ):
            raise ValueError("RR scaler metadata is incomplete or invalid.")
        scaler = cls()
        scaler.center_ = center
        scaler.scale_ = scale
        scaler.n_fit_rows_ = fit_rows
        return scaler

    def to_dict(self) -> dict:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("RRFeatureStandardizer has not been fitted.")
        return {
            "feature_names": list(RR_FEATURE_NAMES),
            "center": self.center_.astype(float).tolist(),
            "scale": self.scale_.astype(float).tolist(),
            "fit_rows": int(self.n_fit_rows_ or 0),
            "scaling": "training_only_median_iqr",
        }
