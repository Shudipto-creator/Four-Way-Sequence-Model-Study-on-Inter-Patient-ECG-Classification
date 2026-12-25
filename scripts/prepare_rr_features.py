"""Prepare split aligned RR feature artifacts using training only scaling statistics."""
from __future__ import annotations

import argparse
from pathlib import Path

from ecgstudy.data.rr_splits import prepare_rr_feature_artifacts
from ecgstudy.experiment import validate_g1_data_approval
from ecgstudy.utils import load_yaml, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--history-beats", type=int, default=5)
    args = parser.parse_args()
    if args.history_beats < 1:
        raise ValueError("--history-beats must be positive.")

    config = load_yaml(args.config)
    data_cfg = config["data"]["mitbih"]
    protocol = str(config.get("protocol", "strict_subject"))
    processed_dir = Path(config["paths"]["processed_data"])
    index_path = processed_dir / f"mitbih_index_{protocol}.csv"
    validate_g1_data_approval(args.config, config, index_path)
    output_dir = processed_dir / "rr_features"
    metadata = prepare_rr_feature_artifacts(
        index_path=index_path,
        output_dir=output_dir,
        sampling_rate_hz=int(data_cfg["sampling_rate"]),
        protocol=protocol,
        history_beats=args.history_beats,
        include_classes=tuple(data_cfg["primary_classes"]),
        config_sha256=sha256_file(args.config),
        require_subject_disjoint=(protocol == "strict_subject"),
    )
    print({
        "protocol": metadata["protocol"],
        "target_classes": metadata["target_classes"],
        "history_beats": metadata["history_beats"],
        "feature_names": metadata["feature_names"],
        "scaler_fit_split": metadata["scaler_fit_split"],
        "scaler_fit_rows": metadata["scaler"]["fit_rows"],
        "split_rows": metadata["target_counts"],
        "future_rr_mode": metadata["deployment_status"],
        "metadata_file": metadata["metadata_file"],
    })


if __name__ == "__main__":
    main()
