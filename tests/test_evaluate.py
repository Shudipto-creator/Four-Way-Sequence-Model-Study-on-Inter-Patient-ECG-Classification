import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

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
