"""One-condition MIT-BIH experiment runner and synthetic CPU demo."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from ecgstudy.data.datasets import EpochCappedSampler, MITBIHWindowDataset
from ecgstudy.data.labels import AAMI_CLASSES, AAMI_MACRO_CLASSES
from ecgstudy.data.splits import load_validation_records, resolve_mitbih_splits
from ecgstudy.evaluate import evaluate_classifier, save_predictions
from ecgstudy.models.factory import (
    assert_parameter_match, build_model, count_parameters, model_capacity_report,
    parameter_match_report,
)
from ecgstudy.train import Trainer, inverse_frequency_weights
from ecgstudy.utils import (
    RUN_COLUMNS, append_csv_row, get_git_commit, get_hardware_info, init_result_ledgers,
    load_config_with_overrides, load_yaml, set_seed, sha256_file, utc_timestamp, write_json_atomic,
)


def validate_g1_data_approval(
    config_path: str | Path,
    config: dict,
    index_path: str | Path,
) -> dict:
    """Refuse training unless the human-reviewed data gate matches this exact run."""
    protocol = str(config.get("protocol", "strict_subject"))
    data_cfg = config["data"]["mitbih"]
    primary_classes = tuple(data_cfg["primary_classes"])
    base_config = load_yaml(config_path)
    base_data_cfg = base_config["data"]["mitbih"]
    protected_data_keys = (
        "database", "sampling_rate", "lead_name", "exclude_records",
        "ds1_records", "ds2_records", "shared_subject_record_pairs",
        "strict_subject_test_exclude_from_ds2", "strict_subject_train_add_from_ds2",
        "validation_records_file", "window_seconds", "bandpass_hz",
        "filter_order", "normalization", "primary_classes",
        "excluded_from_primary_task",
    )
    changed_data_fields = [
        key for key in protected_data_keys
        if data_cfg.get(key) != base_data_cfg.get(key)
    ]
    if changed_data_fields or config.get("protocol", "strict_subject") != base_config.get("protocol", "strict_subject"):
        raise RuntimeError(
            "Training overrides may not alter the G1 reviewed data protocol. "
            f"Changed fields: {changed_data_fields}; protocol changed: "
            f"{config.get('protocol')} != {base_config.get('protocol')}."
        )
    results_root = Path(config["paths"]["results"])
    approval_path = results_root / "gates" / "G1_data_approval.json"
    manifest_path = Path(index_path).parent / f"manifest_{protocol}.json"
    for path in (approval_path, index_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required G1 evidence is missing: {path}. "
                "Preprocess MIT-BIH and complete human review before training."
            )
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_index_files = approval.get("split_index_files", {})
    split_index_hashes = approval.get("split_index_sha256", {})
    for split_name in ("train", "validation", "test"):
        split_path = Path(index_path).with_name(
            f"{Path(index_path).stem}_{split_name}{Path(index_path).suffix}"
        )
        approved_hash = split_index_hashes.get(split_name)
        if (
            not split_path.is_file()
            or split_index_files.get(split_name) != split_path.name
            or not approved_hash
            or approved_hash != sha256_file(split_path)
            or manifest.get("split_index_sha256", {}).get(split_name) != approved_hash
        ):
            raise RuntimeError(
                f"G1 split isolated index for {split_name} is missing or stale."
            )
    checks = {
        "status": approval.get("status") == "approved_after_data_review",
        "source revision": approval.get("git_commit") == get_git_commit(),
        "base configuration": approval.get("config_sha256") == sha256_file(config_path),
        "protocol": approval.get("protocol") == protocol,
        "primary classes": tuple(approval.get("primary_classes", ())) == primary_classes,
        "excluded class policy": tuple(data_cfg.get("excluded_from_primary_task", ())) == ("Q",),
        "processed index": approval.get("index_sha256") == sha256_file(index_path),
        "preprocessing manifest": approval.get("manifest_sha256") == sha256_file(manifest_path),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "G1 approval is stale or incompatible: " + ", ".join(failed)
            + ". Reprocess or re-review the dataset and regenerate G1."
        )
    return approval


G4_TIER_WINDOWS = {
    "A": (0.8, 3.0, 6.0, 12.0),
    "B": (0.8, 3.0, 12.0),
    "C": (0.8, 6.0),
}
REGISTERED_MODEL_FAMILIES = ("bilstm", "transformer", "mamba", "hybrid")


def _require_finite_positive(value, description: str) -> float:
    numeric = float(value)
    if not np.isfinite(numeric) or numeric <= 0:
        raise RuntimeError(f"{description} must be finite and positive.")
    return numeric


def validate_training_gate_approvals(
    config_path: str | Path,
    config: dict,
    window_seconds: float,
    purpose: str = "experiment",
) -> dict:
    """Validate current G2, G3 and G4 approvals before registered model training."""
    if purpose not in {"experiment", "learning_rate_selection", "probe"}:
        raise ValueError("purpose must be experiment, learning_rate_selection, or probe")

    results_root = Path(config["paths"]["results"])
    gate_paths = {
        "G2": results_root / "metadata" / "parameter_match.json",
        "G3": results_root / "gates" / "G3_single_batch_overfit.json",
        "G4": results_root / "gates" / "G4_compute_budget.json",
    }
    current_commit = get_git_commit()
    current_config_hash = sha256_file(config_path)
    reports = {}
    for name, path in gate_paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name} approval is missing: {path}. Complete the preceding gate first."
            )
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("git_commit") != current_commit:
            raise RuntimeError(f"{name} approval belongs to a different source revision.")
        if report.get("config_sha256") != current_config_hash:
            raise RuntimeError(f"{name} approval belongs to a different base configuration.")
        reports[name] = report

    g2, g3, g4 = reports["G2"], reports["G3"], reports["G4"]
    if g2.get("status") != "PASS":
        raise RuntimeError("G2 parameter matching has not passed.")
    counts = g2.get("counts", {})
    if set(counts) != set(REGISTERED_MODEL_FAMILIES):
        raise RuntimeError("G2 does not contain all four registered model families.")
    tolerance = float(config["model"]["parameter_match_tolerance"])
    spread = float(g2.get("relative_spread", float("nan")))
    if not np.isfinite(spread) or spread < 0 or spread > tolerance:
        raise RuntimeError("G2 parameter spread is invalid or outside the registered tolerance.")
    if g2.get("within_target_tolerance") is not True:
        raise RuntimeError("G2 did not explicitly record a pass within the target tolerance.")

    if g3.get("status") != "PASS":
        raise RuntimeError("G3 single batch overfit has not passed.")
    g3_models = g3.get("models", {})
    if set(g3_models) != set(REGISTERED_MODEL_FAMILIES):
        raise RuntimeError("G3 does not contain all four registered model families.")
    failed_g3 = [
        name for name in REGISTERED_MODEL_FAMILIES
        if g3_models[name].get("status") != "PASS"
    ]
    if failed_g3:
        raise RuntimeError(f"G3 has non-passing model checks: {failed_g3}")
    if (
        g3.get("sample_count") != 64
        or tuple(g3.get("primary_classes", ())) != ("N", "S", "V", "F")
    ):
        raise RuntimeError("G3 evidence does not match the registered 64 sample, four class gate.")

    if g4.get("status") != "approved_after_measured_budget_review":
        raise RuntimeError("G4 compute budget has not been explicitly approved.")
    if g4.get("test_records_touched") is not False:
        raise RuntimeError("G4 must not inspect test records.")
    tier = str(g4.get("approved_tier", ""))
    if tier not in G4_TIER_WINDOWS:
        raise RuntimeError(f"G4 has an unknown or unapproved compute tier: {tier!r}.")
    approved_windows = G4_TIER_WINDOWS[tier]
    recorded_windows = tuple(
        float(value)
        for value in g4.get("tier_estimate", {}).get("selected_windows_seconds", ())
    )
    if recorded_windows != approved_windows:
        raise RuntimeError("G4 selected window list does not match its approved tier.")
    g4_models = g4.get("models", {})
    if set(g4_models) != set(REGISTERED_MODEL_FAMILIES):
        raise RuntimeError("G4 lacks the required 3 second measurement for all four models.")

    def check_measurement(name: str, measurement: dict, context: str) -> None:
        if measurement.get("status") != "completed":
            raise RuntimeError(f"G4 {context} is not completed for {name}.")
        _require_finite_positive(
            measurement.get("epoch_time_s"), f"G4 {context} epoch time for {name}"
        )
        _require_finite_positive(
            measurement.get("peak_allocated_mb"), f"G4 {context} peak memory for {name}"
        )

    for name in REGISTERED_MODEL_FAMILIES:
        check_measurement(name, g4_models[name], "3 second baseline")

    if purpose == "learning_rate_selection":
        registered_window = float(
            config["training"].get("learning_rate_selection_window_seconds", 3.0)
        )
        if not np.isclose(float(window_seconds), registered_window):
            raise RuntimeError("Learning rate selection must use its registered validation window.")
        return reports
    if purpose == "probe":
        return reports

    requested_window = float(window_seconds)
    if not any(np.isclose(requested_window, value) for value in approved_windows):
        raise RuntimeError(
            f"Window {requested_window:g}s is not part of approved G4 tier {tier}."
        )
    window_measurements = g4.get("window_measurements", {})
    if set(window_measurements) != set(REGISTERED_MODEL_FAMILIES):
        raise RuntimeError("G4 per window measurements are incomplete.")
    for name in REGISTERED_MODEL_FAMILIES:
        rows = window_measurements[name]
        key = str(float(requested_window))
        if key not in rows:
            raise RuntimeError(f"G4 has no {requested_window:g}s measurement for {name}.")
        check_measurement(name, rows[key], f"{requested_window:g}s")
    return reports


def run_mitbih_condition(
    config_path: str | Path, model_name: str, window_seconds: float,
    seed: int, variant: str = "full", override_path: str | Path | None = None,
    experiment_tag: str | None = None,
) -> dict:
    config = load_config_with_overrides(config_path, override_path)
    data_cfg = config["data"]["mitbih"]
    protocol = config.get("protocol", "strict_subject")
    primary_classes = tuple(data_cfg["primary_classes"])
    if primary_classes != ("N", "S", "V", "F"):
        raise ValueError(
            "The registered primary MIT-BIH task is four-class N/S/V/F. "
            "Change this only through a dated protocol amendment."
        )
    val_records = load_validation_records(data_cfg["validation_records_file"])
    split = resolve_mitbih_splits(protocol, val_records)
    index_path = Path(config["paths"]["processed_data"]) / f"mitbih_index_{protocol}.csv"
    signal_dir = Path(config["paths"]["processed_data"]) / "signals"
    if not index_path.exists():
        raise FileNotFoundError(
            f"Missing {index_path}. Run scripts/preprocess.py with protocol {protocol} first."
        )
    validate_g1_data_approval(config_path, config, index_path)
    validate_training_gate_approvals(
        config_path, config, window_seconds, purpose="experiment"
    )

    parameter_models = {
        name: build_model(name, config, num_classes=len(primary_classes))
        for name in ("bilstm", "transformer", "mamba", "hybrid")
    }
    parameter_tolerance = float(config["model"]["parameter_match_tolerance"])
    if override_path is None and experiment_tag is None and variant == "full":
        parameter_report = assert_parameter_match(
            parameter_models, tolerance=parameter_tolerance,
            hard_limit=float(config["model"]["parameter_match_hard_limit"]),
        )
        if float(parameter_report["relative_spread"]) > parameter_tolerance:
            raise RuntimeError(
                f"Four-model parameter spread {parameter_report['relative_spread']:.4f} "
                f"exceeds target {parameter_tolerance:.4f}."
            )
    else:
        parameter_report = parameter_match_report(parameter_models)
        parameter_report["within_target_tolerance"] = (
            float(parameter_report["relative_spread"]) <= parameter_tolerance
        )
        parameter_report["note"] = (
            "Parameter matching is not enforced for a deliberately changed ablation."
        )
    del parameter_models
    set_seed(seed)
    train_ds = MITBIHWindowDataset(
        index_path, signal_dir, "train", window_seconds, data_cfg["sampling_rate"],
        include_classes=primary_classes,
    )
    val_ds = MITBIHWindowDataset(
        index_path, signal_dir, "validation", window_seconds, data_cfg["sampling_rate"],
        include_classes=primary_classes,
    )
    train_cfg = config["training"]
    batch_size = int(train_cfg.get("micro_batch_size", 32))
    effective_batch = int(train_cfg.get("effective_batch_size", 128))
    sampler = EpochCappedSampler(
        train_ds, normal_cap=int(data_cfg.get("epoch_cap_n", 20000)), seed=seed
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 0)), pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    epoch_normal_cap = int(data_cfg.get("epoch_cap_n", 20000))
    weighting = str(train_cfg.get("class_weighting", "inverse_frequency"))
    if weighting == "inverse_frequency":
        class_weights = inverse_frequency_weights(
            train_ds.labels, len(primary_classes),
            float(train_cfg.get("class_weight_clip", 20.0)),
            normal_cap=epoch_normal_cap,
        )
    elif weighting == "none":
        class_weights = None
    else:
        raise ValueError("training.class_weighting must be inverse_frequency or none")
    model_cfg = config["model"]
    model = build_model(
        model_name, config,
        readout_mode=str(model_cfg.get("readout", "center_plus_global")),
        variant=variant,
        num_classes=len(primary_classes),
    )
    selected_model_capacity = model_capacity_report(model, variant=variant)
    selected_model_capacity["experiment_tag"] = experiment_tag
    if (
        (
            model_name.lower().replace("-", "_") in {"mamba", "bimamba"}
            or (
                model_name.lower().replace("-", "_") in {"hybrid", "gated_hybrid", "mamba_attention"}
                and variant != "attention_only"
            )
        )
        and model.mamba_impl == "fallback"
        and not bool(config["model"].get("allow_slow_fallback_training", False))
    ):
        raise RuntimeError(
            "Full MIT-BIH Mamba and hybrid training requires the official CUDA selective-scan "
            "kernel. Set model.allow_slow_fallback_training=true only for an explicitly "
            "labelled slow-reference experiment."
        )
    hardware = get_hardware_info()
    effective_mamba_impl = (
        "not_used"
        if model_name.lower().replace("-", "_") in {"hybrid", "gated_hybrid", "mamba_attention"}
        and variant == "attention_only"
        else getattr(model, "mamba_impl", "not_applicable")
    )
    run_label = experiment_tag or variant
    run_id = (
        f"mitbih_{model_name.lower()}_{window_seconds:g}s_seed{seed}_"
        f"{protocol}_{run_label}"
    )
    checkpoint_path = Path(config["paths"]["checkpoints"]) / f"{run_id}.pt"
    results_dir = Path(config["paths"]["results"])
    init_result_ledgers(results_dir)
    lr_file = Path("configs/learning_rates.json")
    if not lr_file.exists():
        raise FileNotFoundError("Learning rates have not been selected. Run scripts/select_learning_rates.py first.")
    selected_lrs = json.loads(lr_file.read_text(encoding="utf-8"))
    if selected_lrs.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError(
            "Selected learning rates were generated from a different configuration. "
            "Rerun scripts/select_learning_rates.py."
        )
    if selected_lrs.get("git_commit") != get_git_commit():
        raise RuntimeError(
            "Selected learning rates were generated from a different source revision. "
            "Rerun scripts/select_learning_rates.py."
        )
    lr_key = model_name.lower().replace("-", "_")
    if lr_key not in selected_lrs.get("models", {}):
        raise KeyError(f"No validation-selected learning rate for model {lr_key!r}")
    selected_lr = float(selected_lrs["models"][lr_key]["learning_rate"])
    trainer = Trainer(
        model, learning_rate=selected_lr,
        weight_decay=float(train_cfg["weight_decay"]), class_weights=class_weights,
        gradient_clip=float(train_cfg["gradient_clip_norm"]),
        accumulation_steps=max(1, int(np.ceil(effective_batch / batch_size))),
        warmup_fraction=float(train_cfg["warmup_fraction"]),
        precision=str(train_cfg.get("mixed_precision", "auto")),
    )
    trained = trainer.fit(
        train_loader, val_loader, int(train_cfg["max_epochs"]),
        int(train_cfg["early_stopping_patience"]), checkpoint_path,
    )
    history_path = results_dir / "history" / f"{run_id}.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trained["history"]).to_csv(history_path, index=False)
    config_payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    config_hash = hashlib.sha256(config_payload.encode("utf-8")).hexdigest()
    base_config_hash = sha256_file(config_path)
    # Materialize the held out dataset only after validation has selected the checkpoint.
    test_ds = MITBIHWindowDataset(
        index_path, signal_dir, "test", window_seconds, data_cfg["sampling_rate"],
        include_classes=primary_classes,
    )
    metadata_path = results_dir / "metadata" / f"{run_id}.json"
    run_metadata = {
        "run_id": run_id, "git_commit": get_git_commit(), "config_sha256": config_hash,
        "base_config_sha256": base_config_hash,
        "config_path": str(config_path), "override_path": str(override_path) if override_path else None,
        "experiment_tag": experiment_tag, "config": config, "protocol": protocol,
        "train_records": list(split.train_records),
        "validation_records": list(split.validation_records), "test_records": list(split.test_records),
        "test_examples": len(test_ds),
        "parameter_match": parameter_report,
        "selected_model_capacity": selected_model_capacity,
        "training": trained, "hardware": hardware,
        "mamba_impl": effective_mamba_impl,
        "checkpoint": str(checkpoint_path), "history": str(history_path),
    }
    write_json_atomic(metadata_path, run_metadata)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    metrics, outputs = evaluate_classifier(
        model, test_loader, trainer.device, require_beat_identity=True
    )
    predictions_path = Path(results_dir) / "preds" / f"{run_id}.npz"
    save_predictions(predictions_path, outputs)
    run_metadata.update({
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "history_sha256": sha256_file(history_path),
        "predictions_sha256": sha256_file(predictions_path),
    })
    write_json_atomic(metadata_path, run_metadata)
    patch = int(model_cfg.get("patch_size", 8))
    length_samples = int(round(window_seconds * data_cfg["sampling_rate"]))
    f1, precision, recall = metrics["f1"], metrics["precision"], metrics["recall"]
    row = {
        "run_id": run_id, "timestamp": utc_timestamp(), "git_commit": get_git_commit(),
        "protocol": protocol, "dataset": "MIT-BIH",
        "task": "four-class AAMI-superclass beat classification (N,S,V,F; Q excluded)",
        "model": model.model_name, "variant": run_label, "window_s": window_seconds,
        "sampling_rate_hz": int(data_cfg["sampling_rate"]),
        "length_samples": length_samples, "tokens": int(np.ceil(length_samples / patch)),
        "patch": patch, "seed": seed, "lr": selected_lr,
        "effective_batch": effective_batch,
        "params": selected_model_capacity["trainable_parameters"],
        "epochs_run": trained["epochs_run"], "best_epoch": trained["best_epoch"],
        "val_macro_f1": trained["best_val_macro_f1"],
        "val_primary_metric": trained["best_val_macro_f1"],
        "test_macro_f1_4": metrics["macro_f1_4"],
        "test_macro_f1_5": metrics["macro_f1_5"],
        "test_primary_metric": metrics["macro_f1_4"],
        "f1_N": f1["N"], "f1_S": f1["S"], "f1_V": f1["V"], "f1_F": f1["F"],
        "f1_Q": f1.get("Q", ""),
        "prec_N": precision["N"], "rec_N": recall["N"],
        "prec_S": precision["S"], "rec_S": recall["S"],
        "prec_V": precision["V"], "rec_V": recall["V"],
        "prec_F": precision["F"], "rec_F": recall["F"],
        "prec_Q": precision.get("Q", ""), "rec_Q": recall.get("Q", ""),
        "support_N": metrics["support"]["N"], "support_S": metrics["support"]["S"],
        "support_V": metrics["support"]["V"], "support_F": metrics["support"]["F"],
        "support_Q": metrics["support"].get("Q", ""),
        "test_auroc": "", "train_time_s": trained["train_time_s"],
        "epoch_time_s": trained["mean_epoch_time_s"],
        "train_epoch_time_s": trained["mean_train_epoch_time_s"],
        "train_samples_per_epoch": trained["mean_samples_per_epoch"],
        "train_throughput_sps": trained["mean_train_throughput_sps"],
        "gpu": hardware["gpu"],
        "precision_mode": trained["precision_mode"],
        "mamba_impl": effective_mamba_impl,
        "attn_impl": getattr(model, "attn_impl", "not_applicable"),
        "epoch_cap_N": epoch_normal_cap,
        "config_sha256": config_hash,
        "notes": (
            "Primary task is four-class N/S/V/F. Q annotations remain in the source "
            "index for provenance but are outside the model target space and all "
            "primary evaluation denominators. Test evaluated once after validation-only "
            "checkpoint selection."
        ),
    }
    append_csv_row(results_dir / "runs.csv", row, RUN_COLUMNS)
    return {"run_id": run_id, "metrics": metrics, "training": trained, "checkpoint": str(checkpoint_path)}

def _synthetic_ecg(count: int, seed: int):
    rng = np.random.default_rng(seed)
    x = np.zeros((count, 1, 288), dtype=np.float32)
    demo_classes = AAMI_MACRO_CLASSES
    y = np.arange(count, dtype=np.int64) % len(demo_classes)
    t = np.arange(288, dtype=np.float32)
    for i, label in enumerate(y):
        baseline = 0.04 * np.sin(2 * np.pi * t / (45 + 3 * label))
        amplitude = [1.0, 0.7, 1.35, 1.1][label]
        width = [3.5, 5.0, 2.4, 7.0][label]
        qrs = amplitude * np.exp(-0.5 * ((t - 144.0) / width) ** 2)
        p_wave = 0.12 * np.exp(-0.5 * ((t - 95.0) / 8.0) ** 2)
        twave = 0.2 * np.exp(-0.5 * ((t - 185.0) / 13.0) ** 2)
        x[i, 0] = baseline + qrs + p_wave + twave + rng.normal(0, 0.035, len(t))
    return torch.from_numpy(x), torch.from_numpy(y)

def run_demo(results_dir: str | Path = "results/demo", seed: int = 17) -> dict:
    """Two synthetic development records and two synthetic test records, CPU-safe."""
    from ecgstudy.models.factory import build_model
    from ecgstudy.metrics import multiclass_metrics
    from torch.utils.data import DataLoader, TensorDataset
    result_root = Path(results_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    train_x, train_y = _synthetic_ecg(100, seed)
    test_x, test_y = _synthetic_ecg(50, seed + 1)
    if set(train_y.unique().tolist()) != set(range(len(AAMI_MACRO_CLASSES))):
        raise RuntimeError("The synthetic demo must cover exactly the four primary classes.")
    # Each side is explicitly associated with two synthetic record IDs.
    train_meta = torch.arange(len(train_y)) % 2
    test_meta = torch.arange(len(test_y)) % 2 + 2
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=20, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=25, shuffle=False)
    small_cfg = {
        "model": {
            "num_classes": len(AAMI_MACRO_CLASSES),
            "d_model": 32, "patch_size": 8, "dropout": 0.05,
            "lstm": {"layers": 1, "hidden_per_direction": 32},
            "transformer": {"layers": 1, "heads": 4, "ffn_multiplier": 2, "attention_backend": "sdpa"},
            "mamba": {"layers": 1, "d_state": 4, "d_conv": 3, "expand": 1.0, "implementation": "fallback"},
            "hybrid": {"layers": 1, "d_state": 4, "d_conv": 3, "mamba_expand": 1.0,
                       "attention_dim": 16, "attention_heads": 4, "local_radius": 2,
                       "summary_tokens": 4, "summary_pool": "mean", "gate": "per_channel",
                       "implementation": "fallback"},
        }
    }
    reports = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in ("bilstm", "transformer", "mamba", "hybrid"):
        set_seed(seed)
        model = build_model(
            name, small_cfg, num_classes=len(AAMI_MACRO_CLASSES),
            readout_mode="center_plus_global",
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        started = time.perf_counter()
        for _ in range(2):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                if tuple(logits.shape) != (len(y), len(AAMI_MACRO_CLASSES)):
                    raise RuntimeError(
                        f"{name} demo model emitted {tuple(logits.shape)}, expected "
                        f"({len(y)}, {len(AAMI_MACRO_CLASSES)})."
                    )
                loss = torch.nn.functional.cross_entropy(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        targets, preds = [], []
        with torch.inference_mode():
            for x, y in test_loader:
                logits = model(x.to(device))
                targets.append(y.numpy())
                preds.append(logits.argmax(dim=-1).cpu().numpy())
        metrics = multiclass_metrics(
            np.concatenate(targets), np.concatenate(preds),
            class_names=AAMI_MACRO_CLASSES,
        )
        reports[name] = {
            "metrics": metrics, "parameters": count_parameters(model),
            "num_classes": len(AAMI_MACRO_CLASSES),
            "class_names": list(AAMI_MACRO_CLASSES),
            "training_seconds": time.perf_counter() - started,
            "synthetic_train_records": sorted(train_meta.unique().tolist()),
            "synthetic_test_records": sorted(test_meta.unique().tolist()),
        }
    # The demo outputs are explicitly isolated from the real-experiment ledgers.
    import json
    (result_root / "demo_summary.json").write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    return reports
