"""Filter and index MIT-BIH records for the selected split protocol."""
from __future__ import annotations
import argparse
from pathlib import Path
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.data.windows import preprocess_mitbih
from ecgstudy.utils import load_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--dataset", choices=["mitbih"], default="mitbih")
    parser.add_argument("--protocol", choices=["strict_subject", "canonical_record"], default=None)
    args = parser.parse_args()
    config = load_yaml(args.config)
    data = config["data"]["mitbih"]
    protocol = args.protocol or config.get("protocol", "strict_subject")
    validation = load_validation_records(data["validation_records_file"])
    split = resolve_mitbih_splits(protocol, validation)
    raw_dir = Path(config["paths"]["raw_data"]) / "mitbih"
    output_dir = Path(config["paths"]["processed_data"])
    frame = preprocess_mitbih(
        raw_dir, output_dir, split, data["lead_name"], int(data["sampling_rate"]),
        tuple(data["bandpass_hz"]), int(data["filter_order"]),
    )
    print(f"Indexed {len(frame):,} beats for protocol={protocol}")
    print(frame.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    print(f"Records, train={len(split.train_records)}, validation={len(split.validation_records)}, test={len(split.test_records)}")
    print("Check class counts before starting training.")

if __name__ == "__main__":
    main()
