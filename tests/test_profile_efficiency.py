import math

import torch
from torch import nn

from ecgstudy.profile_efficiency import measure_inference, profile_scaling


class TinyConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = type("StemInfo", (), {"patch_size": 4})()
        self.layer = nn.Conv1d(1, 2, kernel_size=1)

    def forward(self, x):
        return self.layer(x)


class FallbackModel(TinyConv):
    mamba_impl = "fallback"


def test_cpu_inference_measurement_returns_finite_latency():
    model = TinyConv()
    example = torch.randn(2, 1, 16)
    result = measure_inference(model, example, warmup=1, runs=3, device="cpu")
    assert result["status"] == "completed"
    assert math.isfinite(result["latency_ms_median"])
    assert result["latency_ms_median"] > 0
    assert result["oom"] is False


def test_reference_mamba_is_not_misreported_as_a_large_scale_gpu_benchmark():
    model = FallbackModel()
    rows = profile_scaling(
        model, input_channels=1, lengths_samples=[32, 512],
        batch_size=1, device="cpu", warmup=0, runs=1,
    )
    assert [row["status"] for row in rows] == ["skipped", "skipped"]
    assert all("pure-PyTorch" in row["skip_reason"] for row in rows)



def test_efficiency_script_uses_the_central_result_schema():
    from pathlib import Path
    source = Path("scripts/profile_efficiency.py").read_text(encoding="utf-8")
    assert "EFFICIENCY_COLUMNS" in source
    assert "COLUMNS = EFFICIENCY_COLUMNS" in source
    assert "init_result_ledgers(root)" in source
