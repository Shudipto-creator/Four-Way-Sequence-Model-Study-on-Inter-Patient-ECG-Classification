import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

from ecgstudy.evaluate import evaluate_classifier


class FourClassLogitDataset(Dataset):
    class_names = ("N", "S", "V", "F")

    def __len__(self):
        return 4

    def __getitem__(self, index):
        logits = torch.full((4,), -10.0)
        logits[index] = 10.0
        metadata = {
            "record": 100,
            "sample": index * 100,
            "subject_group": "patient_100",
        }
        return logits, torch.tensor(index, dtype=torch.long), metadata


class IdentityClassifier(nn.Module):
    def forward(self, x, center_sample=None):
        return x


def test_evaluate_classifier_uses_filtered_four_class_task_space():
    loader = DataLoader(FourClassLogitDataset(), batch_size=2, shuffle=False)
    metrics, predictions = evaluate_classifier(IdentityClassifier(), loader, device="cpu")

    assert tuple(metrics["precision"]) == ("N", "S", "V", "F")
    assert tuple(metrics["support"]) == ("N", "S", "V", "F")
    assert "Q" not in metrics["f1"]
    assert np.isnan(metrics["macro_f1_5"])
    assert metrics["macro_f1_4"] == 1.0
    np.testing.assert_array_equal(predictions["y_true"], np.arange(4))
    np.testing.assert_array_equal(predictions["y_pred"], np.arange(4))


class MissingSampleMetadataDataset(FourClassLogitDataset):
    def __getitem__(self, index):
        logits, target, metadata = super().__getitem__(index)
        metadata.pop("sample")
        return logits, target, metadata


class DuplicateBeatIdentityDataset(FourClassLogitDataset):
    def __getitem__(self, index):
        logits, target, metadata = super().__getitem__(index)
        metadata["sample"] = 100
        return logits, target, metadata


class ConflictingSubjectIdentityDataset(FourClassLogitDataset):
    def __getitem__(self, index):
        logits, target, metadata = super().__getitem__(index)
        metadata["subject_group"] = f"patient_{index}"
        return logits, target, metadata


def test_mitbih_evaluation_requires_complete_beat_identity():
    loader = DataLoader(MissingSampleMetadataDataset(), batch_size=2, shuffle=False)
    with pytest.raises(ValueError, match="sample"):
        evaluate_classifier(
            IdentityClassifier(), loader, device="cpu", require_beat_identity=True
        )


def test_mitbih_evaluation_rejects_duplicate_beat_identity():
    loader = DataLoader(DuplicateBeatIdentityDataset(), batch_size=2, shuffle=False)
    with pytest.raises(ValueError, match="duplicate record and sample"):
        evaluate_classifier(
            IdentityClassifier(), loader, device="cpu", require_beat_identity=True
        )


def test_mitbih_evaluation_rejects_conflicting_subject_identity():
    loader = DataLoader(ConflictingSubjectIdentityDataset(), batch_size=2, shuffle=False)
    with pytest.raises(ValueError, match="multiple patient"):
        evaluate_classifier(
            IdentityClassifier(), loader, device="cpu", require_beat_identity=True
        )


def test_mitbih_evaluation_exports_complete_identity_arrays():
    loader = DataLoader(FourClassLogitDataset(), batch_size=2, shuffle=False)
    _, predictions = evaluate_classifier(
        IdentityClassifier(), loader, device="cpu", require_beat_identity=True
    )
    np.testing.assert_array_equal(predictions["records"], np.asarray([100] * 4))
    np.testing.assert_array_equal(predictions["samples"], np.asarray([0, 100, 200, 300]))
    np.testing.assert_array_equal(predictions["subject_groups"], np.asarray(["patient_100"] * 4))



def test_mitbih_evaluation_rejects_partial_test_sampler():
    dataset = FourClassLogitDataset()
    loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=SubsetRandomSampler([0, 1, 2]),
    )
    with pytest.raises(ValueError, match="partial test evaluation"):
        evaluate_classifier(
            IdentityClassifier(), loader, device="cpu", require_beat_identity=True
        )



class RRIdentityClassifier(nn.Module):
    def forward(self, x, center_sample=None, rr_features=None):
        assert rr_features is not None
        assert rr_features.shape[1] == 9
        return x


class RRFeatureLogitDataset(FourClassLogitDataset):
    def __getitem__(self, index):
        logits, target, metadata = super().__getitem__(index)
        metadata["rr_features"] = torch.ones(9, dtype=torch.float32) * index
        return logits, target, metadata


def test_evaluation_passes_optional_rr_features_to_model():
    loader = DataLoader(RRFeatureLogitDataset(), batch_size=2, shuffle=False)
    metrics, predictions = evaluate_classifier(
        RRIdentityClassifier(), loader, device="cpu", require_beat_identity=True
    )
    assert metrics["macro_f1_4"] == 1.0
    np.testing.assert_array_equal(predictions["y_true"], np.arange(4))
