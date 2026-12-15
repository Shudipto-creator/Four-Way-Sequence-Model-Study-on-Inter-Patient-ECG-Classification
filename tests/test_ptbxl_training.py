from types import MethodType

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ecgstudy.ptbxl_train import PTBXLTrainer


def test_ptbxl_checkpoint_selection_uses_validation_macro_auroc():
    torch.manual_seed(8)
    model = nn.Sequential(nn.Flatten(), nn.Linear(1, 5))
    trainer = PTBXLTrainer(
        model, learning_rate=1e-3, device="cpu", precision="fp32",
        accumulation_steps=1,
    )
    x = torch.ones(4, 1)
    y = torch.zeros(4, 5)
    metadata = torch.zeros(4, 1)
    train_loader = DataLoader(TensorDataset(x, y, metadata), batch_size=2)

    y_validation = np.asarray([
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32)
    probabilities = y_validation * 0.9 + (1.0 - y_validation) * 0.1
    auroc_values = iter([0.70, 0.91, 0.82])

    def controlled_validation(self, loader, thresholds=None):
        return {
            "loss": 0.5,
            "macro_auroc": next(auroc_values),
            "macro_f1": 0.5,
        }, y_validation, probabilities

    trainer.evaluate = MethodType(controlled_validation, trainer)
    fit = trainer.fit(
        train_loader, train_loader, epochs=3, patience=5, checkpoint_path=None
    )

    assert fit["best_epoch"] == 2
    assert fit["best_val_macro_auroc"] == pytest.approx(0.91)
    assert len(fit["history"]) == 3
    assert "epoch_time_s" in fit["history"][0]
    assert "train_samples" in fit["history"][0]
    assert "train_throughput_sps" in fit["history"][0]
    assert fit["mean_samples_per_epoch"] > 0
    assert fit["mean_train_throughput_sps"] > 0
