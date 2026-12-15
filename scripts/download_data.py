"""Download MIT-BIH and/or PTB-XL from PhysioNet."""
from __future__ import annotations
import argparse
from pathlib import Path
from ecgstudy.data.download import download_mitbih, download_ptbxl
from ecgstudy.utils import load_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mitbih", "ptbxl", "all"], default="mitbih")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--raw-dir", default=None)
    args = parser.parse_args()
    config = load_yaml(args.config)
    root = Path(args.raw_dir or config["paths"]["raw_data"])
    if args.dataset in ("mitbih", "all"):
        path = download_mitbih(root / "mitbih")
        print(f"MIT-BIH downloaded to {path}")
    if args.dataset in ("ptbxl", "all"):
        path = download_ptbxl(root / "ptbxl")
        print(f"PTB-XL downloaded to {path}")

if __name__ == "__main__":
    main()
