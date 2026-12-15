"""Profile inference on real ECG validation windows and synthetic scaling inputs."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.models.factory import build_model
from ecgstudy.profile_efficiency import measure_inference, profile_scaling
from ecgstudy.utils import append_csv_row, get_hardware_info, load_yaml

COLUMNS = [
    "model", "attn_backend", "mode", "length_samples", "tokens", "batch",
    "latency_ms_median", "latency_ms_iqr", "peak_mem_mb", "oom",
    "status", "skip_reason", "mamba_impl", "gpu", "timestamp", "git_commit",
]


def build_profile_models(name, config, attention_backends):
    """Build both attention implementations without inventing a model-family alias."""
    if name != "transformer":
        yield build_model(name, config)
        return
    for backend in attention_backends:
        local_config = copy.deepcopy(config)
        local_config["model"]["transformer"]["attention_backend"] = backend
        yield build_model(name, local_config)


def append_result(root: Path, model, mode: str, row: dict):
    row.update({
        "model": model.model_name,
        "attn_backend": getattr(model, "attn_impl", "not_applicable"),
        "mode": mode,
        "mamba_impl": getattr(model, "mamba_impl", "not_applicable"),
        "gpu": get_hardware_info()["gpu"],
    })
    append_csv_row(root / "efficiency.csv", row, COLUMNS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--models", nargs="+", default=["bilstm", "transformer", "mamba", "hybrid"]
    )
    parser.add_argument(
        "--attention-backends", nargs="+", choices=["naive", "sdpa"],
        default=["naive", "sdpa"],
    )
    parser.add_argument("--lengths", nargs="+", type=int, default=None)
    parser.add_argument("--windows", nargs="+", type=float, default=[0.8, 3.0, 6.0, 12.0])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 32])
    parser.add_argument("--mode", choices=["real", "synthetic"], default="synthetic")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    config = load_yaml(args.config)
    root = Path(config["paths"]["results"])
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "synthetic":
        lengths = args.lengths or config["evaluation"]["scaling_lengths_samples"]
        for name in args.models:
            for model in build_profile_models(name, config, args.attention_backends):
                rows = profile_scaling(
                    model, input_channels=1, lengths_samples=lengths, batch_size=1,
                    device=device, warmup=args.warmup, runs=args.runs,
                )
                for row in rows:
                    append_result(root, model, "synthetic", row)
                    print(row)
        return

    data = config["data"]["mitbih"]
    protocol = config.get("protocol", "strict_subject")
    index = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    signal_dir = Path(config["paths"]["processed_data"]) / "signals"
    if not index.exists():
        raise FileNotFoundError(
            f"Missing processed MIT-BIH index {index}. Run scripts/preprocess.py first."
        )

    for name in args.models:
        for model in build_profile_models(name, config, args.attention_backends):
            for window in args.windows:
                dataset = MITBIHWindowDataset(
                    index, signal_dir, "validation", window, int(data["sampling_rate"])
                )
                for batch_size in args.batches:
                    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                    x, _y, _metadata = next(iter(loader))
                    tokens = int(
                        (x.shape[-1] + model.stem.patch_size - 1) // model.stem.patch_size
                    )
                    reference_scan = (
                        getattr(model, "mamba_impl", "not_applicable") == "fallback"
                    )
                    if reference_scan and (
                        device.type != "cuda" or batch_size > 1 or tokens > 64
                    ):
                        measured = {
                            "latency_ms_median": float("nan"),
                            "latency_ms_iqr": float("nan"),
                            "peak_mem_mb": float("nan"),
                            "oom": False,
                            "status": "skipped",
                            "skip_reason": (
                                "pure-PyTorch Mamba scan is not suitable for this "
                                "benchmark scale or device"
                            ),
                        }
                    else:
                        try:
                            measured = measure_inference(
                                model, x, warmup=args.warmup, runs=args.runs, device=device
                            )
                            measured["status"] = "completed"
                            measured["skip_reason"] = ""
                        except torch.cuda.OutOfMemoryError:
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            measured = {
                                "latency_ms_median": float("nan"),
                                "latency_ms_iqr": float("nan"),
                                "peak_mem_mb": float("nan"),
                                "oom": True,
                                "status": "oom",
                                "skip_reason": "",
                            }
                    row = {
                        **measured,
                        "length_samples": int(x.shape[-1]),
                        "tokens": tokens,
                        "batch": int(batch_size),
                    }
                    append_result(root, model, "real", row)
                    print({
                        "model": model.model_name,
                        "window_seconds": window,
                        "attention_backend": getattr(model, "attn_impl", "not_applicable"),
                        **row,
                    })


if __name__ == "__main__":
    main()
