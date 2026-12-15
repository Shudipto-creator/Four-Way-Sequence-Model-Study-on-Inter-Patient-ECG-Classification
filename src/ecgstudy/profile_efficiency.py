"""Inference latency and peak-memory profiling with explicit OOM records."""
from __future__ import annotations
import time
import numpy as np
import torch
from ecgstudy.utils import get_git_commit, get_hardware_info, utc_timestamp

def _synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def measure_inference(
    model, example: torch.Tensor, warmup: int = 20, runs: int = 100,
    device: str | torch.device = "auto",
) -> dict:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = model.to(device).eval()
    x = example.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(int(warmup)):
            _ = model(x)
        _synchronize(device)
        timings = []
        for _ in range(int(runs)):
            _synchronize(device)
            start = time.perf_counter()
            _ = model(x)
            _synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    peak = (
        torch.cuda.max_memory_allocated(device) / (1024.0**2)
        if device.type == "cuda" else float("nan")
    )
    values = np.asarray(timings, dtype=np.float64)
    q1, q3 = np.quantile(values, [0.25, 0.75])
    return {
        "latency_ms_median": float(np.median(values)),
        "latency_ms_iqr": float(q3 - q1),
        "peak_mem_mb": float(peak),
        "oom": False,
    }

def profile_scaling(
    model, input_channels: int, lengths_samples: list[int],
    batch_size: int = 1, device: str | torch.device = "auto",
    warmup: int = 5, runs: int = 20,
) -> list[dict]:
    """Profile lengths independently and preserve OOMs as rows."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    rows = []
    for length in lengths_samples:
        patch = model.stem.patch_size
        x = torch.randn(batch_size, input_channels, int(length), device=device)
        token_count = int(np.ceil(length / patch))
        uses_reference_scan = getattr(model, "mamba_impl", "not_applicable") == "fallback"
        if uses_reference_scan and (device.type != "cuda" or batch_size > 1 or token_count > 64):
            result = {
                "latency_ms_median": float("nan"), "latency_ms_iqr": float("nan"),
                "peak_mem_mb": float("nan"), "oom": False, "status": "skipped",
                "skip_reason": "pure-PyTorch Mamba scan is not suitable for this benchmark scale/device",
            }
        else:
            try:
                result = measure_inference(model, x, warmup, runs, device)
                result["status"] = "completed"
                result["skip_reason"] = ""
            except torch.cuda.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                result = {
                    "latency_ms_median": float("nan"), "latency_ms_iqr": float("nan"),
                    "peak_mem_mb": float("nan"), "oom": True, "status": "oom",
                    "skip_reason": "",
                }
        rows.append({
            **result, "length_samples": int(length),
            "tokens": int(np.ceil(length / patch)), "batch": int(batch_size),
            "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
            "gpu": get_hardware_info()["gpu"],
            "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
        })
    return rows
