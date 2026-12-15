"""Synchronized inference latency and memory profiling utilities."""
from __future__ import annotations

import math
import time
from typing import Iterable

import numpy as np
import torch

from ecgstudy.utils import get_git_commit, utc_timestamp


def _device(value: str | torch.device) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def measure_inference(
    model: torch.nn.Module,
    example: torch.Tensor,
    warmup: int = 20,
    runs: int = 100,
    device: str | torch.device = "auto",
) -> dict:
    """Measure forward latency and peak allocated memory with device synchronization."""
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be non-negative and runs must be positive")
    selected_device = _device(device)
    model = model.to(selected_device).eval()
    inputs = example.to(selected_device)
    if selected_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(selected_device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(inputs)
        if selected_device.type == "cuda":
            torch.cuda.synchronize(selected_device)
            torch.cuda.reset_peak_memory_stats(selected_device)

        elapsed_ms = np.empty(runs, dtype=np.float64)
        for index in range(runs):
            if selected_device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                model(inputs)
                end.record()
                end.synchronize()
                elapsed_ms[index] = start.elapsed_time(end)
            else:
                start_time = time.perf_counter()
                model(inputs)
                elapsed_ms[index] = (time.perf_counter() - start_time) * 1000.0

    median = float(np.median(elapsed_ms))
    q25, q75 = np.quantile(elapsed_ms, [0.25, 0.75])
    peak_memory = (
        float(torch.cuda.max_memory_allocated(selected_device) / (1024.0**2))
        if selected_device.type == "cuda" else float("nan")
    )
    return {
        "latency_ms_median": median,
        "latency_ms_iqr": float(q75 - q25),
        "peak_mem_mb": peak_memory,
        "oom": False,
        "status": "completed",
        "skip_reason": "",
    }


def profile_scaling(
    model: torch.nn.Module,
    input_channels: int,
    lengths_samples: Iterable[int],
    batch_size: int = 1,
    device: str | torch.device = "auto",
    warmup: int = 20,
    runs: int = 100,
) -> list[dict]:
    """Profile increasing lengths, retaining OOM and unsupported-scale rows."""
    selected_device = _device(device)
    if input_channels < 1 or batch_size < 1:
        raise ValueError("input_channels and batch_size must be positive")
    patch_size = int(getattr(getattr(model, "stem", None), "patch_size", 1))
    mamba_impl = getattr(model, "mamba_impl", "not_applicable")
    rows = []

    for length in lengths_samples:
        length = int(length)
        if length < 1:
            raise ValueError("Every sequence length must be positive")
        tokens = int(math.ceil(length / patch_size))
        base = {
            "length_samples": length,
            "tokens": tokens,
            "batch": int(batch_size),
            "mamba_impl": mamba_impl,
            "gpu": (
                torch.cuda.get_device_name(selected_device)
                if selected_device.type == "cuda" and torch.cuda.is_available()
                else "CPU"
            ),
            "timestamp": utc_timestamp(),
            "git_commit": get_git_commit(),
        }

        if mamba_impl == "fallback" and (
            selected_device.type != "cuda" or batch_size > 1 or tokens > 64
        ):
            rows.append({
                **base,
                "latency_ms_median": float("nan"),
                "latency_ms_iqr": float("nan"),
                "peak_mem_mb": float("nan"),
                "oom": False,
                "status": "skipped",
                "skip_reason": (
                    "pure-PyTorch selective scan is not benchmarked on CPU, "
                    "multi-example batches, or sequences above 64 tokens"
                ),
            })
            continue

        try:
            example = torch.randn(
                batch_size, input_channels, length, device=selected_device
            )
            measured = measure_inference(
                model, example, warmup=warmup, runs=runs, device=selected_device
            )
            rows.append({**base, **measured})
        except torch.cuda.OutOfMemoryError:
            if selected_device.type == "cuda":
                torch.cuda.empty_cache()
            rows.append({
                **base,
                "latency_ms_median": float("nan"),
                "latency_ms_iqr": float("nan"),
                "peak_mem_mb": float("nan"),
                "oom": True,
                "status": "oom",
                "skip_reason": "",
            })
        except RuntimeError as exc:
            message = str(exc).lower()
            if selected_device.type == "cuda" and (
                "out of memory" in message or "cuda error: memory allocation" in message
            ):
                torch.cuda.empty_cache()
                rows.append({
                    **base,
                    "latency_ms_median": float("nan"),
                    "latency_ms_iqr": float("nan"),
                    "peak_mem_mb": float("nan"),
                    "oom": True,
                    "status": "oom",
                    "skip_reason": "",
                })
            else:
                raise
    return rows
