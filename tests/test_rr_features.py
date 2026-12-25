import numpy as np
import pandas as pd
import pytest

from ecgstudy.data.rr_features import (
    RR_FEATURE_NAMES,
    RRFeatureStandardizer,
    derive_rr_features,
)


def test_rr_features_use_all_aami_timestamps_including_q_without_using_labels():
    annotations = pd.DataFrame({
        "record": [100, 100, 100, 100],
        "sample": [100, 200, 500, 900],
        "label": ["N", "Q", "V", "N"],
        "symbol": ["N", "/", "V", "N"],
    })
    targets = pd.DataFrame({
        "record": [100, 100, 100],
        "sample": [500, 900, 200],
    })
    first = derive_rr_features(annotations, targets, sampling_rate_hz=360)
    annotations[["label", "symbol"]] = [
        ["F", "N"], ["S", "V"], ["Q", "/"], ["V", "F"]
    ]
    second = derive_rr_features(annotations, targets, sampling_rate_hz=360)

    np.testing.assert_array_equal(first, second)
    target_500 = first[0]
    assert target_500[0] == pytest.approx(300 / 360)
    assert target_500[1] == pytest.approx(400 / 360)
    assert target_500[2] == pytest.approx(200 / 360)
    assert target_500[6:].tolist() == [1.0, 1.0, 1.0]


def test_rr_feature_boundaries_are_masked_not_encoded_as_fake_zero_intervals():
    annotations = pd.DataFrame({
        "record": [100, 100, 100],
        "sample": [100, 200, 500],
    })
    targets = annotations.copy()
    features = derive_rr_features(annotations, targets, sampling_rate_hz=100)

    assert features[0, 0] == 0.0
    assert features[0, 6:].tolist() == [0.0, 1.0, 0.0]
    assert features[-1, 1] == 0.0
    assert features[-1, 6:].tolist() == [1.0, 0.0, 1.0]


def test_rr_features_never_cross_record_boundaries():
    annotations = pd.DataFrame({
        "record": [100, 100, 200, 200],
        "sample": [100, 500, 200, 800],
    })
    targets = pd.DataFrame({
        "record": [100, 200],
        "sample": [500, 200],
    })
    features = derive_rr_features(annotations, targets, sampling_rate_hz=100)

    assert features[0, 0] == pytest.approx(4.0)
    assert features[0, 1] == 0.0
    assert features[1, 0] == 0.0
    assert features[1, 1] == pytest.approx(6.0)


def test_rr_features_reject_duplicate_annotation_positions():
    annotations = pd.DataFrame({
        "record": [100, 100, 100],
        "sample": [100, 200, 200],
    })
    targets = pd.DataFrame({"record": [100], "sample": [200]})
    with pytest.raises(ValueError, match="duplicate or non-increasing"):
        derive_rr_features(annotations, targets, sampling_rate_hz=360)


def test_rr_features_reject_targets_absent_from_annotation_index():
    annotations = pd.DataFrame({
        "record": [100, 100],
        "sample": [100, 200],
    })
    targets = pd.DataFrame({"record": [100], "sample": [300]})
    with pytest.raises(ValueError, match="absent from annotation_index"):
        derive_rr_features(annotations, targets, sampling_rate_hz=360)


def test_rr_feature_standardizer_uses_training_statistics_and_preserves_masks():
    training = np.asarray([
        [0.2, 0.4, 0.3, 0.8, 1.2, 0.5, 1, 1, 1],
        [0.3, 0.5, 0.3, 1.0, 1.7, 0.6, 1, 1, 1],
        [0.0, 0.6, 0.4, 0.0, 1.5, 0.0, 0, 1, 1],
        [0.4, 0.0, 0.35, 1.2, 0.0, 0.0, 1, 0, 1],
    ], dtype=np.float32)
    validation = np.asarray([
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 1, 1, 1]
    ], dtype=np.float32)

    scaler = RRFeatureStandardizer().fit(training)
    before = scaler.to_dict()
    transformed = scaler.transform(validation)
    after = scaler.to_dict()

    assert before == after
    assert transformed.shape == validation.shape
    assert transformed[0, 6:].tolist() == [1.0, 1.0, 1.0]
    expected_first = (
        validation[0, 0] - scaler.center_[0]
    ) / scaler.scale_[0]
    assert transformed[0, 0] == pytest.approx(expected_first)
    assert scaler.to_dict()["fit_rows"] == len(training)


def test_rr_feature_standardizer_zeros_missing_values_and_rejects_unfitted_transform():
    scaler = RRFeatureStandardizer()
    with pytest.raises(RuntimeError, match="fitted on training data"):
        scaler.transform(np.zeros((1, len(RR_FEATURE_NAMES)), dtype=np.float32))

    training = np.asarray([
        [0.2, 0.0, 0.3, 1.0, 0.0, 0.0, 1, 0, 1],
        [0.3, 0.4, 0.3, 1.0, 1.3, 0.75, 1, 1, 1],
    ], dtype=np.float32)
    scaler.fit(training)
    transformed = scaler.transform(training)
    assert transformed[0, 1] == 0.0
    assert transformed[0, 4] == 0.0
    assert transformed[0, 5] == 0.0
    assert transformed[0, 6:].tolist() == [1.0, 0.0, 1.0]


def test_rr_feature_standardizer_rejects_invalid_masks():
    scaler = RRFeatureStandardizer()
    invalid = np.zeros((2, len(RR_FEATURE_NAMES)), dtype=np.float32)
    invalid[0, 6] = 0.5
    with pytest.raises(ValueError, match="only zero or one"):
        scaler.fit(invalid)



def test_rr_split_preparation_fits_scaler_on_training_split_only(tmp_path):
    import pandas as pd

    from ecgstudy.data.rr_splits import prepare_rr_feature_splits

    rows = []
    for split, record, labels, samples in (
        ("train", 100, ["N", "Q", "S", "V", "F"], [100, 200, 500, 900, 1300]),
        ("validation", 101, ["N", "Q", "S", "V", "F"], [100, 400, 1000, 1800, 2600]),
        ("test", 102, ["N", "Q", "S", "V", "F"], [100, 600, 1600, 3000, 5000]),
    ):
        for label, sample in zip(labels, samples):
            rows.append({
                "record": record, "sample": sample, "label": label,
                "split": split, "subject_group": f"subject_{record}",
            })
    full = pd.DataFrame(rows)
    base = tmp_path / "mitbih_index_strict_subject.csv"
    full.to_csv(base, index=False)
    for split in ("train", "validation", "test"):
        full.loc[full["split"] == split].to_csv(
            tmp_path / f"mitbih_index_strict_subject_{split}.csv", index=False
        )

    prepared = prepare_rr_feature_splits(base, sampling_rate_hz=100)
    assert prepared.metadata["scaler_fit_split"] == "train"
    assert prepared.metadata["q_annotations_used_as_timing_landmarks"] is True
    assert prepared.metadata["annotation_symbols_or_labels_used_as_features"] is False
    assert prepared.metadata["deployment_status"] == "oracle, offline, annotation assisted"
    assert prepared.features["train"].shape == (4, 9)
    assert prepared.features["validation"].shape == (4, 9)
    assert prepared.features["test"].shape == (4, 9)
    assert prepared.metadata["scaler"]["fit_rows"] == 4
    assert prepared.metadata["q_annotation_count_in_combined_index"] == 3
    assert set(prepared.identities) == {"train", "validation", "test"}
    assert prepared.identities["train"].shape == (4, 2)

    altered = full.copy()
    altered.loc[altered["split"] == "validation", "sample"] *= 4
    altered.loc[altered["split"] == "test", "sample"] *= 5
    altered.to_csv(base, index=False)
    for split in ("train", "validation", "test"):
        altered.loc[altered["split"] == split].to_csv(
            tmp_path / f"mitbih_index_strict_subject_{split}.csv", index=False
        )
    changed = prepare_rr_feature_splits(base, sampling_rate_hz=100)
    assert changed.metadata["scaler"]["center"] == prepared.metadata["scaler"]["center"]
    assert changed.metadata["scaler"]["scale"] == prepared.metadata["scaler"]["scale"]


from ecgstudy.data.rr_splits import prepare_rr_feature_artifacts


def test_prepare_rr_feature_artifacts_fit_only_primary_training_classes(tmp_path):
    import pandas as pd

    from ecgstudy.data.rr_splits import prepare_rr_feature_artifacts

    processed = tmp_path / "processed"
    processed.mkdir()
    rows = []
    for split, record, labels, samples in (
        ("train", 100, ["N", "Q", "S", "V", "F"], [100, 200, 500, 900, 1300]),
        ("validation", 200, ["N", "Q", "S"], [100, 600, 1500]),
        ("test", 300, ["N", "Q", "V"], [100, 700, 1900]),
    ):
        for label, sample in zip(labels, samples):
            rows.append({
                "record": record, "sample": sample, "label": label,
                "split": split, "subject_group": f"patient_{record}",
            })
    full = pd.DataFrame(rows)
    base = processed / "mitbih_index_strict_subject.csv"
    full.to_csv(base, index=False)
    for split in ("train", "validation", "test"):
        full.loc[full["split"] == split].to_csv(
            base.with_name(f"{base.stem}_{split}{base.suffix}"), index=False
        )

    output = processed / "rr_features"
    metadata = prepare_rr_feature_artifacts(
        index_path=base,
        output_dir=output,
        sampling_rate_hz=100,
        protocol="strict_subject",
        history_beats=2,
        config_sha256="config_sha",
    )
    assert metadata["feature_semantics"]["normalization_fit_split"] == "train"
    assert metadata["scaler"]["fit_rows"] == 4
    assert metadata["target_classes"] == ["N", "S", "V", "F"]
    assert metadata["split_artifacts"]["train"]["rows"] == 4
    assert metadata["split_artifacts"]["validation"]["rows"] == 2
    assert metadata["split_artifacts"]["test"]["rows"] == 2
    assert metadata["q_annotation_count_in_combined_index"] == 3
    assert metadata["git_commit"]
    assert metadata["split_artifacts"]["train"]["sha256"]



def test_rr_split_preparation_rejects_stale_split_index_rows(tmp_path):
    import pandas as pd
    from ecgstudy.data.rr_splits import prepare_rr_feature_splits

    rows = []
    for split, record in (("train", 100), ("validation", 101), ("test", 102)):
        for label, sample in zip(("N", "Q", "S"), (100, 200, 500)):
            rows.append({
                "record": record, "sample": sample, "label": label,
                "split": split, "subject_group": f"subject_{record}",
            })
    full = pd.DataFrame(rows)
    base = tmp_path / "mitbih_index_strict_subject.csv"
    full.to_csv(base, index=False)
    for split in ("train", "validation", "test"):
        full.loc[full["split"] == split].to_csv(
            tmp_path / f"mitbih_index_strict_subject_{split}.csv", index=False
        )
    stale = full.loc[full["split"] == "test"].copy()
    stale.loc[stale.index[0], "sample"] = 120
    stale.to_csv(
        tmp_path / "mitbih_index_strict_subject_test.csv", index=False
    )
    with pytest.raises(ValueError, match="not an exact identity preserving subset"):
        prepare_rr_feature_splits(base, sampling_rate_hz=100)



def test_rr_preparation_rejects_patient_overlap_only_for_strict_subject_protocol(tmp_path):
    import pandas as pd
    from ecgstudy.data.rr_splits import prepare_rr_feature_splits

    rows = []
    for split, record in (("train", 100), ("validation", 101), ("test", 102)):
        for label, sample in zip(("N", "Q", "S"), (100, 200, 500)):
            rows.append({
                "record": record,
                "sample": sample,
                "label": label,
                "split": split,
                "subject_group": "same_patient",
            })
    full = pd.DataFrame(rows)
    base = tmp_path / "mitbih_index_strict_subject.csv"
    full.to_csv(base, index=False)
    for split in ("train", "validation", "test"):
        full.loc[full["split"] == split].to_csv(
            tmp_path / f"mitbih_index_strict_subject_{split}.csv", index=False
        )

    with pytest.raises(ValueError, match="Strict subject split leakage"):
        prepare_rr_feature_splits(base, sampling_rate_hz=100)

    allowed = prepare_rr_feature_splits(
        base, sampling_rate_hz=100, require_subject_disjoint=False
    )
    assert allowed.metadata["require_subject_disjoint"] is False


def test_rr_preparation_rejects_duplicate_split_target_identities(tmp_path):
    import pandas as pd
    from ecgstudy.data.rr_splits import prepare_rr_feature_splits

    rows = []
    for split, record in (("train", 100), ("validation", 101), ("test", 102)):
        for label, sample in zip(("N", "Q", "S"), (100, 200, 500)):
            rows.append({
                "record": record,
                "sample": sample,
                "label": label,
                "split": split,
                "subject_group": f"patient_{record}",
            })
    full = pd.DataFrame(rows)
    base = tmp_path / "mitbih_index_strict_subject.csv"
    full.to_csv(base, index=False)
    for split in ("train", "validation", "test"):
        full.loc[full["split"] == split].to_csv(
            tmp_path / f"mitbih_index_strict_subject_{split}.csv", index=False
        )
    path = tmp_path / "mitbih_index_strict_subject_train.csv"
    duplicate = pd.read_csv(path)
    duplicate = pd.concat([duplicate, duplicate.iloc[[0]]], ignore_index=True)
    duplicate.to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate record and sample identities"):
        prepare_rr_feature_splits(base, sampling_rate_hz=100)
