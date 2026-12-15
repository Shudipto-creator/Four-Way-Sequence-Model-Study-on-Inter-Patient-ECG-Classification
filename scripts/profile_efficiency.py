"""Profile model inference at real and synthetic sequence lengths."""
from __future__ import annotations
import argparse
from pathlib import Path
from ecgstudy.models.factory import build_model
from ecgstudy.profile_efficiency import profile_scaling
from ecgstudy.utils import append_csv_row, load_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--models", nargs="+", default=["bilstm", "transformer", "mamba", "hybrid"])
    parser.add_argument("--lengths", nargs="+", type=int, default=None)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--mode", choices=["real", "synthetic"], default="synthetic")
    args = parser.parse_args()
    config = load_yaml(args.config)
    lengths = args.lengths or config["evaluation"]["scaling_lengths_samples"]
    root = Path(config["paths"]["results"])
    root.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        model = build_model(name, config)
        rows = profile_scaling(
            model, input_channels=1, lengths_samples=lengths,
            batch_size=args.batch, warmup=5, runs=20,
        )
        columns = [
            "model","attn_backend","mode","length_samples","tokens","batch",
            "latency_ms_median","latency_ms_iqr","peak_mem_mb","oom",
            "mamba_impl","gpu","timestamp","git_commit"
        ]
        for row in rows:
            row.update({
                "model": model.model_name,
                "attn_backend": getattr(model, "attn_impl", ""),
                "mode": args.mode, "batch": args.batch,
            })
            append_csv_row(root / "efficiency.csv", row, columns)
            print(row)

if __name__ == "__main__":
    main()
