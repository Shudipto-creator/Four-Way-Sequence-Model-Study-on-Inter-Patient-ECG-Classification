import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ecgstudy.train import Trainer


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 5)

    def forward(self, x, center_sample=None):
        return self.linear(x)


def test_accumulated_weighted_batches_match_one_effective_batch():
    torch.manual_seed(123)
    x = torch.randn(5, 3)
    y = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    metadata = torch.zeros(5, 1)
    dataset = TensorDataset(x, y, metadata)
    full_loader = DataLoader(dataset, batch_size=5, shuffle=False)
    micro_loader = DataLoader(dataset, batch_size=2, shuffle=False)
    validation_loader = DataLoader(dataset, batch_size=5, shuffle=False)
    initial = TinyClassifier()
    model_full = copy.deepcopy(initial)
    model_accumulated = copy.deepcopy(initial)
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    full = Trainer(
        model_full, learning_rate=1e-2, weight_decay=0.01,
        class_weights=weights, device="cpu", precision="fp32",
        accumulation_steps=1, warmup_fraction=0.05,
    )
    accumulated = Trainer(
        model_accumulated, learning_rate=1e-2, weight_decay=0.01,
        class_weights=weights, device="cpu", precision="fp32",
        accumulation_steps=3, warmup_fraction=0.05,
    )
    full.fit(full_loader, validation_loader, epochs=1, patience=2)
    accumulated.fit(micro_loader, validation_loader, epochs=1, patience=2)

    for expected, actual in zip(model_full.parameters(), model_accumulated.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)



def test_training_history_reports_samples_and_throughput():
    torch.manual_seed(45)
    dataset = TensorDataset(
        torch.randn(6, 3),
        torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long),
        torch.zeros(6, 1),
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = TinyClassifier()
    trainer = Trainer(
        model, learning_rate=1e-3, device="cpu", precision="fp32",
        accumulation_steps=2,
    )
    result = trainer.fit(loader, loader, epochs=1, patience=1)
    assert result["mean_samples_per_epoch"] == 6
    assert result["mean_train_throughput_sps"] > 0
    assert result["history"][0]["train_samples"] == 6
    assert result["history"][0]["train_throughput_sps"] > 0



def _trainer_for_cuda_precision_selection():
    """Create a CPU trainer and mock its device for precision policy tests."""
    trainer = Trainer(TinyClassifier(), device="cpu", precision="fp32")
    trainer.device = torch.device("cuda")
    return trainer


def test_auto_precision_uses_fp16_on_turing_even_if_torch_reports_bf16(monkeypatch):
    trainer = _trainer_for_cuda_precision_selection()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert trainer._select_precision("auto") == "fp16"


def test_auto_precision_uses_bf16_on_ampere_with_native_support(monkeypatch):
    trainer = _trainer_for_cuda_precision_selection()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert trainer._select_precision("auto") == "bf16"


def test_explicit_bf16_is_rejected_on_turing(monkeypatch):
    trainer = _trainer_for_cuda_precision_selection()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    with pytest.raises(RuntimeError, match="native BF16 support"):
        trainer._select_precision("bf16")



class RRFeatureClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(9, 5)
        self.seen_rr_shapes = []

    def forward(self, x, center_sample=None, rr_features=None):
        assert rr_features is not None
        self.seen_rr_shapes.append(tuple(rr_features.shape))
        return self.linear(rr_features)


def test_trainer_passes_optional_rr_features_to_model():
    torch.manual_seed(66)
    x = torch.randn(8, 1, 32)
    y = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.long)
    rr = torch.randn(8, 9)
    records = torch.arange(8)
    dataset = [
        (x[index], y[index], {"rr_features": rr[index]})
        for index in range(len(y))
    ]
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    model = RRFeatureClassifier()
    trainer = Trainer(model, learning_rate=1e-3, device="cpu", precision="fp32")
    result = trainer.fit(loader, loader, epochs=1, patience=1)
    assert result["epochs_run"] == 1
    assert model.seen_rr_shapes
    assert set(model.seen_rr_shapes) == {(4, 9)}
