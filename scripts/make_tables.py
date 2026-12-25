"""Build the report tables from recorded experiment artifacts only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.models.factory import build_model, count_parameters
from ecgstudy.utils import (
    get_hardware_info, load_yaml, validate_artifact_revision,
)


def write_table(frame: pd.DataFrame, output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / f"{name}.csv", index=False)
    (output / f"{name}.md").write_text(
        frame.to_markdown(index=False) if not frame.empty else "No recorded evidence yet.\n",
        encoding="utf-8",
    )


def read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    validate_artifact_revision(frame, f"table input {path.name}")
    return frame


def table_datasets(config: dict, results: Path) -> pd.DataFrame:
    data = config["data"]["mitbih"]
    protocol = config.get("protocol", "strict_subject")
    split = resolve_mitbih_splits(
        protocol, load_validation_records(data["validation_records_file"])
    )
    rows = [
        {
            "dataset": "MIT-BIH",
            "protocol": protocol,
            "split": name,
            "records": len(records),
            "record_ids": ",".join(str(item) for item in records),
            "sampling_rate_hz": data["sampling_rate"],
        }
        for name, records in (
            ("train", split.train_records),
            ("validation", split.validation_records),
            ("test", split.test_records),
        )
    ]
    manifest_path = Path(config["paths"]["processed_data"]) / f"manifest_{protocol}.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        support = manifest.get("class_support", {})
        for row in rows:
            row["class_support"] = json.dumps({
                label: int(splits.get(row["split"], 0))
                for label, splits in support.items()
            }, sort_keys=True)
    else:
        for row in rows:
            row["class_support"] = "not collected, preprocessing not run"

    ptbxl_meta = Path(config["paths"]["raw_data"]) / "ptbxl" / "ptbxl_database.csv"
    if ptbxl_meta.is_file():
        metadata = pd.read_csv(ptbxl_meta)
        fold_map = {
            "train": metadata["strat_fold"].isin(range(1, 9)),
            "validation": metadata["strat_fold"] == 9,
            "test": metadata["strat_fold"] == 10,
        }
        for split_name, mask in fold_map.items():
            rows.append({
                "dataset": "PTB-XL",
                "protocol": "official_strat_fold",
                "split": split_name,
                "records": int(mask.sum()),
                "record_ids": "",
                "sampling_rate_hz": "100 or 500",
                "class_support": "multi-label, five diagnostic superclasses",
            })
    else:
        rows.append({
            "dataset": "PTB-XL", "protocol": "official_strat_fold",
            "split": "all", "records": "not downloaded", "record_ids": "",
            "sampling_rate_hz": "100 or 500",
            "class_support": "multi-label, five diagnostic superclasses",
        })
    return pd.DataFrame(rows)


def table_hyperparameters(config: dict, results: Path) -> pd.DataFrame:
    training = config["training"]
    model = config["model"]
    rows = [
        ("Optimizer", training.get("optimizer", "AdamW")),
        ("Weight decay", training.get("weight_decay")),
        ("Learning rate selection grid", json.dumps(training.get("learning_rate_grid", []))),
        ("Learning rate selection window (s)", training.get("learning_rate_selection_window_seconds")),
        ("Warmup fraction", training.get("warmup_fraction")),
        ("Scheduler", training.get("scheduler")),
        ("Effective batch size", training.get("effective_batch_size")),
        ("Micro batch size", training.get("micro_batch_size")),
        ("Maximum epochs", training.get("max_epochs")),
        ("Early stopping patience", training.get("early_stopping_patience")),
        ("Gradient clipping", training.get("gradient_clip_norm")),
        ("Mixed precision", training.get("mixed_precision")),
        ("Class weighting", training.get("class_weighting", "inverse_frequency")),
        ("Class weight clip", training.get("class_weight_clip")),
        ("Seeds", json.dumps(config.get("seeds", []))),
        ("MIT BIH windows (s)", json.dumps(config["data"]["mitbih"].get("window_seconds", []))),
        ("Shared embedding width", model.get("d_model")),
        ("Patch size", model.get("patch_size")),
        ("Readout", model.get("readout")),
        ("Parameter match target", model.get("parameter_match_tolerance")),
        ("Parameter match hard limit", model.get("parameter_match_hard_limit")),
        ("Mamba implementation", model.get("mamba", {}).get("implementation")),
        ("Hybrid local radius", model.get("hybrid", {}).get("local_radius")),
        ("Hybrid summary tokens", model.get("hybrid", {}).get("summary_tokens")),
        ("Hybrid summary pooling", model.get("hybrid", {}).get("summary_pool")),
        ("Hybrid gate", model.get("hybrid", {}).get("gate")),
    ]
    selected_path = Path("configs/learning_rates.json")
    if selected_path.is_file():
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        for name, item in selected.get("models", {}).items():
            rows.append((f"Selected learning rate, {name}", item.get("learning_rate")))
            rows.append((f"LR validation score, {name}", item.get("best_validation_macro_f1")))
    else:
        for name in ("bilstm", "transformer", "mamba", "hybrid"):
            rows.append((f"Selected learning rate, {name}", "not selected"))
    return pd.DataFrame(rows, columns=["hyperparameter", "value"])


def table_parameter_counts(config: dict, results: Path) -> pd.DataFrame:
    path = results / "metadata" / "parameter_match.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        models = {
            name: build_model(name, config)
            for name in ("bilstm", "transformer", "mamba", "hybrid")
        }
        report = {
            "counts": {name: count_parameters(model) for name, model in models.items()},
            "relative_spread": None,
            "status": "counts computed from configured architectures, no saved gate report",
        }
    counts = report.get("counts", {})
    return pd.DataFrame([
        {
            "model": name,
            "trainable_parameters": value,
            "relative_spread": report.get("relative_spread"),
            "status": report.get("status", "recorded"),
        }
        for name, value in counts.items()
    ])


def table_main_results(runs: pd.DataFrame, results_root: Path) -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame()
    required = {"dataset", "variant", "model", "protocol", "window_s", "sampling_rate_hz", "test_primary_metric"}
    if missing := required - set(runs.columns):
        raise ValueError(f"runs.csv missing fields: {sorted(missing)}")
    full = runs.loc[runs["variant"].astype(str) == "full"].copy()
    full["test_primary_metric"] = pd.to_numeric(full["test_primary_metric"], errors="coerce")
    full = full.dropna(subset=["test_primary_metric"])
    if full.empty:
        return pd.DataFrame()
    grouped = full.groupby(
        ["protocol", "dataset", "model", "window_s", "sampling_rate_hz"],
        dropna=False,
    )["test_primary_metric"].agg(
        seed_count="count", mean="mean", std="std"
    ).reset_index()
    ci_path = results_root / "statistics" / "macro_f1_seed_averaged_ci.csv"
    if ci_path.is_file():
        ci = pd.read_csv(ci_path)
        mit = ci.loc[ci["protocol"].notna()].copy()
        grouped = grouped.merge(
            mit[["protocol", "window_s", "model", "ci_low", "ci_high"]],
            on=["protocol", "window_s", "model"], how="left",
        )
    else:
        grouped["ci_low"] = np.nan
        grouped["ci_high"] = np.nan
    return grouped


def table_class_metrics(
    runs: pd.DataFrame,
    primary_classes: tuple[str, ...] = ("N", "S", "V", "F"),
) -> pd.DataFrame:
    metric_columns = [
        name for label in primary_classes
        for name in (f"prec_{label}", f"rec_{label}", f"f1_{label}", f"support_{label}")
        if name in runs.columns
    ]
    if runs.empty or not metric_columns:
        return pd.DataFrame()
    full = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"].astype(str) == "full")
    ].copy()
    for column in metric_columns:
        full[column] = pd.to_numeric(full[column], errors="coerce")
    return full.groupby(
        ["protocol", "model", "window_s"], dropna=False
    )[metric_columns].agg(["count", "mean", "std"]).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    root = Path(args.results)
    output = root / "tables"
    config = load_yaml(args.config)
    runs = read_csv(root / "runs.csv")
    efficiency = read_csv(root / "efficiency.csv")
    probe = read_csv(root / "probe.csv")

    write_table(table_datasets(config, root), output, "T1_datasets_and_splits")
    write_table(table_hyperparameters(config, root), output, "T2_hyperparameters")
    write_table(table_parameter_counts(config, root), output, "T3_parameter_counts")
    write_table(table_main_results(runs, root), output, "T4_main_results")
    write_table(
        table_class_metrics(runs, tuple(config["data"]["mitbih"]["primary_classes"])),
        output, "T5_per_class_metrics",
    )

    paired_path = root / "statistics" / "paired_patient_bootstrap_seed_averaged.csv"
    write_table(read_csv(paired_path), output, "T6_paired_model_differences")

    if not efficiency.empty:
        efficiency_summary = efficiency.copy()
        numeric_fields = [
            field for field in (
                "latency_ms_median", "latency_ms_iqr", "peak_mem_mb",
                "train_throughput_sps",
            ) if field in efficiency_summary
        ]
        for field in numeric_fields:
            efficiency_summary[field] = pd.to_numeric(efficiency_summary[field], errors="coerce")
        efficiency_summary = efficiency_summary.groupby(
            ["model", "attn_backend", "mode", "length_samples", "tokens", "batch",
             "status", "oom", "mamba_impl", "gpu"],
            dropna=False,
        )[numeric_fields].median().reset_index()
    else:
        efficiency_summary = pd.DataFrame()
    write_table(efficiency_summary, output, "T7_efficiency")
    if not runs.empty and {"train_samples_per_epoch", "train_throughput_sps"}.issubset(runs.columns):
        training_rows = runs.copy()
        for field in ("epoch_time_s", "train_samples_per_epoch", "train_throughput_sps"):
            training_rows[field] = pd.to_numeric(training_rows[field], errors="coerce")
        training_summary = training_rows.groupby(
            ["dataset", "model", "window_s", "sampling_rate_hz", "effective_batch",
             "gpu", "precision_mode", "mamba_impl"],
            dropna=False,
        )[["epoch_time_s", "train_samples_per_epoch", "train_throughput_sps"]].agg(
            ["count", "mean", "std"]
        ).reset_index()
    else:
        training_summary = pd.DataFrame()
    write_table(training_summary, output, "T7_training_throughput")
    ptb_rows = runs.loc[runs["dataset"] == "PTB-XL"].copy() if not runs.empty else pd.DataFrame()
    if not ptb_rows.empty:
        for field in ("test_auroc", "test_macro_f1_5"):
            ptb_rows[field] = pd.to_numeric(ptb_rows[field], errors="coerce")
        ptb_summary = ptb_rows.groupby(
            ["model", "sampling_rate_hz"], dropna=False
        )[["test_auroc", "test_macro_f1_5"]].agg(["count", "mean", "std"]).reset_index()
    else:
        ptb_summary = pd.DataFrame()
    write_table(ptb_summary, output, "T8_ptbxl_results")

    probe_summary = read_csv(
        root / "statistics" / "probe_accuracy_seed_averaged.csv"
    )
    write_table(probe_summary, output, "T9_recall_probe")

    write_table(
        read_csv(root / "statistics" / "probe_pairwise_accuracy.csv"),
        output,
        "T9b_paired_probe_differences",
    )

    ablation_rows = runs.loc[
        (runs["dataset"] == "MIT-BIH") &
        (runs["model"].astype(str).str.contains("Hybrid", case=False, na=False)) &
        (runs["variant"].astype(str) != "full")
    ].copy() if not runs.empty else pd.DataFrame()
    if not ablation_rows.empty:
        ablation_rows["test_macro_f1_4"] = pd.to_numeric(ablation_rows["test_macro_f1_4"], errors="coerce")
        ablations = ablation_rows.groupby(
            ["protocol", "variant", "window_s"], dropna=False
        )["test_macro_f1_4"].agg(["count", "mean", "std"]).reset_index()
    else:
        ablations = pd.DataFrame()
    write_table(ablations, output, "T10_hybrid_ablations")

    hypothesis_path = root / "statistics" / "hypothesis_verdicts.csv"
    if hypothesis_path.is_file():
        hypothesis_rows = read_csv(hypothesis_path)
    else:
        hypothesis_rows = pd.DataFrame([
            ("H1", "Context gain", "not_evaluated", "Requires matched window results and patient cluster intervals."),
            ("H2", "Mamba versus Transformer context gap", "not_evaluated", "Requires multi length MIT BIH results."),
            ("H3", "Sequence scaling", "not_evaluated", "Requires completed synthetic latency and memory series."),
            ("H4", "Exact recall", "not_evaluated", "Requires paired probe predictions."),
            ("H5a", "Full hybrid versus Transformer probe", "not_evaluated", "Requires paired probe predictions."),
            ("H5b", "Local only hybrid versus Mamba probe", "not_evaluated", "Requires paired probe predictions."),
            ("H5c", "Hybrid versus Mamba at 12 seconds", "not_evaluated", "Requires matched MIT BIH results."),
            ("H5d", "Hybrid efficiency slopes", "not_evaluated", "Requires completed Mamba and hybrid scaling fits."),
        ], columns=["hypothesis", "claim", "verdict", "evidence"])
    write_table(hypothesis_rows, output, "T11_hypothesis_verdicts")

    gate_path = root / "gates" / "G4_compute_budget.json"
    hardware = get_hardware_info()
    if gate_path.is_file():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        hardware = {**gate.get("hardware", {}), "git_commit": gate.get("git_commit"),
                    "config_sha256": gate.get("config_sha256"), "tier_status": gate.get("status"),
                    "approved_tier": gate.get("approved_tier")}
    hardware_rows = [{"field": key, "value": value} for key, value in hardware.items()]
    write_table(pd.DataFrame(hardware_rows), output, "T12_hardware_and_software")

    print(f"Generated report tables in {output}. Any unrun analysis remains explicitly marked.")


if __name__ == "__main__":
    main()
