"""Create exploratory gate, selective-step, attention, and confident-error figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ecgstudy.data.datasets import MITBIHWindowDataset
from ecgstudy.models.factory import build_model
from ecgstudy.utils import load_yaml, validate_artifact_revision


LABELS = ("N", "S", "V", "F")
LABEL_TO_ID = {name: index for index, name in enumerate(LABELS)}


def save_figure(fig, output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def model_family(value: str) -> str:
    name = str(value).lower()
    if "hybrid" in name:
        return "hybrid"
    if "transformer" in name:
        return "transformer"
    if "mamba" in name:
        return "mamba"
    if "lstm" in name:
        return "bilstm"
    return name


def load_predictions(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"y_true", "y_pred", "probabilities", "records", "samples"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} lacks arrays: {sorted(missing)}")
        return {key: archive[key].copy() for key in required}


def load_selected_runs(results_root: Path, config: dict) -> dict[str, pd.Series]:
    ledger = results_root / "runs.csv"
    if not ledger.is_file():
        return {}
    runs = pd.read_csv(ledger)
    validate_artifact_revision(runs, "interpretability run ledger")
    required = {
        "run_id", "dataset", "variant", "model", "window_s",
        "val_macro_f1", "seed",
    }
    if required - set(runs.columns):
        raise ValueError(f"runs.csv lacks columns: {sorted(required - set(runs.columns))}")
    selected = runs.loc[
        (runs["dataset"] == "MIT-BIH")
        & (runs["variant"].astype(str) == "full")
    ].copy()
    if selected.empty:
        return {}
    selected["family"] = selected["model"].map(model_family)
    selected["val_macro_f1"] = pd.to_numeric(selected["val_macro_f1"], errors="coerce")
    selected = selected.dropna(subset=["val_macro_f1"])
    output = {}
    for family, group in selected.groupby("family"):
        # Select the window and seed only by validation performance.
        row = group.sort_values(
            ["val_macro_f1", "seed"], ascending=[False, True]
        ).iloc[0]
        output[family] = row
    return output


def load_model_for_run(
    family: str,
    row: pd.Series,
    config: dict,
    config_path: str,
    checkpoints_root: Path,
    device: torch.device,
):
    checkpoint = checkpoints_root / f"{row['run_id']}.pt"
    metadata_path = Path(config["paths"]["results"]) / "metadata" / f"{row['run_id']}.json"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing for {row['run_id']}: {checkpoint}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Run metadata is missing for {row['run_id']}: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("run_id") != row["run_id"]:
        raise ValueError(f"Run metadata identity mismatch for {row['run_id']}")
    run_config = metadata.get("config", config)
    if metadata.get("config_sha256") != row.get("config_sha256"):
        raise ValueError(f"Run configuration fingerprint mismatch for {row['run_id']}")
    run_config["paths"] = config["paths"]
    primary_classes = tuple(run_config["data"]["mitbih"]["primary_classes"])
    model = build_model(family, run_config, num_classes=len(primary_classes))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    sampling_rate = int(run_config["data"]["mitbih"]["sampling_rate"])
    index_path = (
        Path(run_config["paths"]["processed_data"])
        / f"mitbih_index_{run_config.get('protocol', 'strict_subject')}.csv"
    )
    signal_dir = Path(run_config["paths"]["processed_data"]) / "signals"
    dataset = MITBIHWindowDataset(
        index_path, signal_dir, "test", float(row["window_s"]), sampling_rate,
        include_classes=primary_classes,
    )
    predictions_path = Path(config["paths"]["results"]) / "preds" / f"{row['run_id']}.npz"
    predictions = load_predictions(predictions_path)
    if len(predictions["y_true"]) != len(dataset):
        raise ValueError(
            f"Prediction count does not match test dataset for {row['run_id']}"
        )
    return model, dataset, predictions, checkpoint


def find_dataset_index(dataset: MITBIHWindowDataset, record: int, sample: int) -> int:
    locations = np.flatnonzero(
        (dataset.records == int(record))
        & (dataset.frame["sample"].to_numpy(dtype=np.int64) == int(sample))
    )
    if len(locations) != 1:
        raise ValueError(f"Could not uniquely locate test beat {record}/{sample}")
    return int(locations[0])


@torch.inference_mode()
def predict_aux(model, x: torch.Tensor, device: torch.device):
    return model(
        x.to(device),
        return_aux=True,
    )


def plot_hybrid_gate(
    model, dataset, predictions: dict, device: torch.device,
    output: Path, run_id: str, sampling_rate: int,
):
    true = predictions["y_true"]
    predicted = predictions["y_pred"]
    probabilities = predictions["probabilities"]
    correct = np.flatnonzero(true == predicted)
    candidates = correct if len(correct) else np.arange(len(true))
    selected = int(candidates[np.argmax(probabilities[candidates].max(axis=1))])
    record, sample = int(predictions["records"][selected]), int(predictions["samples"][selected])
    item_index = find_dataset_index(dataset, record, sample)
    x, y, metadata = dataset[item_index]
    logits, aux = predict_aux(model, x.unsqueeze(0), device)
    gate_values = aux.get("gate_values", [])
    if not gate_values:
        print("F12 not generated: selected hybrid checkpoint did not return gate values.")
        return
    gate = torch.stack(
        [value.float().mean(dim=-1).squeeze(0).cpu() for value in gate_values]
    ).mean(dim=0).numpy()
    waveform = x.squeeze(0).cpu().numpy()
    time_s = (np.arange(len(waveform)) - len(waveform) // 2) / sampling_rate
    token_time = (
        (np.arange(len(gate)) * model.stem.patch_size + model.stem.patch_size / 2)
        - len(waveform) / 2
    ) / sampling_rate
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True, constrained_layout=True)
    axes[0].plot(time_s, waveform, linewidth=0.8)
    axes[0].set(ylabel="Normalized ECG", title="Hybrid gate on a held out MIT BIH beat")
    axes[1].plot(token_time, gate, linewidth=1.2)
    axes[1].set(
        xlabel="Time relative to annotated R peak (s)",
        ylabel="Mean gate value",
        ylim=(0, 1),
    )
    for ax in axes:
        ax.grid(True, alpha=0.2)
    prediction = int(logits.argmax(dim=-1).item())
    fig.suptitle(
        f"Hybrid gate, true {LABELS[int(y)]}, predicted {LABELS[prediction]}, "
        f"record {record}, sample {sample}. Exploratory only."
    )
    save_figure(fig, output, "F12_hybrid_gate")


def plot_mamba_delta(
    model, dataset, predictions: dict, device: torch.device,
    output: Path, sampling_rate: int,
):
    true = predictions["y_true"]
    predicted = predictions["y_pred"]
    probabilities = predictions["probabilities"]
    correct = np.flatnonzero(true == predicted)
    candidates = correct if len(correct) else np.arange(len(true))
    selected = int(candidates[np.argmax(probabilities[candidates].max(axis=1))])
    record, sample = int(predictions["records"][selected]), int(predictions["samples"][selected])
    item_index = find_dataset_index(dataset, record, sample)
    x, y, _metadata = dataset[item_index]
    logits, aux = predict_aux(model, x.unsqueeze(0), device)
    delta_blocks = aux.get("delta_values", [])
    if not delta_blocks:
        print("F13 not generated: selected Mamba checkpoint returned no delta values.")
        return
    wave = x.squeeze(0).cpu().numpy()
    time_s = (np.arange(len(wave)) - len(wave) // 2) / sampling_rate
    fig, axes = plt.subplots(len(delta_blocks) + 1, 1, figsize=(10, 2.2 * (len(delta_blocks) + 1)),
                             constrained_layout=True)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    axes[0].plot(time_s, wave, linewidth=0.8)
    axes[0].set(ylabel="Normalized ECG", title="Held out waveform and selective step size")
    for index, block in enumerate(delta_blocks, start=1):
        forward = block.get("delta_forward")
        backward = block.get("delta_backward")
        if forward is None:
            print("F13 not generated: official Mamba delta reconstruction is unavailable.")
            plt.close(fig)
            return
        values = forward.float().mean(dim=-1).squeeze(0).cpu().numpy()
        tokens = np.arange(len(values))
        token_time = (tokens * model.stem.patch_size + model.stem.patch_size / 2
                      - len(wave) / 2) / sampling_rate
        axes[index].plot(token_time, values, label="Forward delta", linewidth=1.0)
        if backward is not None:
            reverse = backward.float().mean(dim=-1).squeeze(0).cpu().numpy()
            axes[index].plot(token_time, reverse, label="Reverse delta", linewidth=1.0)
        axes[index].set(ylabel=f"Layer {index} mean delta")
        axes[index].legend(fontsize=7)
    axes[-1].set_xlabel("Time relative to annotated R peak (s)")
    for ax in axes:
        ax.grid(True, alpha=0.2)
    prediction = int(logits.argmax(dim=-1).item())
    fig.suptitle(
        f"Mamba selective step size, true {LABELS[int(y)]}, predicted {LABELS[prediction]}. "
        "Exploratory only."
    )
    save_figure(fig, output, "F13_mamba_selective_step")


def plot_transformer_attention(
    model, dataset, predictions: dict, device: torch.device,
    output: Path, sampling_rate: int,
):
    true = predictions["y_true"]
    predicted = predictions["y_pred"]
    confidence = predictions["probabilities"].max(axis=1)
    errors = np.flatnonzero(true != predicted)
    preferred = errors if len(errors) else np.flatnonzero(true == predicted)
    selected = int(preferred[np.argmax(confidence[preferred])])
    record, sample = int(predictions["records"][selected]), int(predictions["samples"][selected])
    item_index = find_dataset_index(dataset, record, sample)
    x, y, _metadata = dataset[item_index]
    logits, aux = predict_aux(model, x.unsqueeze(0), device)
    attention = aux.get("attention_maps", [])
    if not attention or attention[-1] is None:
        print("F14 not generated: selected Transformer checkpoint returned no attention map.")
        return
    weights = attention[-1].float().mean(dim=1).squeeze(0).cpu().numpy()
    waveform = x.squeeze(0).cpu().numpy()
    time_s = (np.arange(len(waveform)) - len(waveform) // 2) / sampling_rate
    token_times = (
        np.arange(weights.shape[0]) * model.stem.patch_size
        + model.stem.patch_size / 2 - len(waveform) / 2
    ) / sampling_rate
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 8), constrained_layout=True)
    axes[0].plot(time_s, waveform, linewidth=0.8)
    axes[0].set(xlabel="Time relative to annotated R peak (s)", ylabel="Normalized ECG")
    image = axes[1].imshow(
        weights, aspect="auto", origin="lower",
        extent=[token_times[0], token_times[-1], token_times[0], token_times[-1]],
        interpolation="nearest", cmap="viridis",
    )
    axes[1].set(
        xlabel="Key token time (s)", ylabel="Query token time (s)",
        title="Last Transformer layer, attention averaged over heads",
    )
    fig.colorbar(image, ax=axes[1], label="Attention weight")
    prediction = int(logits.argmax(dim=-1).item())
    fig.suptitle(
        f"Transformer attention, true {LABELS[int(y)]}, predicted {LABELS[prediction]}. "
        "Exploratory only."
    )
    save_figure(fig, output, "F14_transformer_attention")


def error_case_rows(
    family: str, row: pd.Series, dataset: MITBIHWindowDataset,
    predictions: dict, output: Path, sampling_rate: int,
) -> list[dict]:
    y_true = predictions["y_true"].astype(np.int64)
    y_pred = predictions["y_pred"].astype(np.int64)
    probabilities = predictions["probabilities"].astype(np.float64)
    pairs = {
        "S_vs_N": ({1, 0}),
        "V_vs_F": ({2, 3}),
    }
    cases = []
    for pair_name, class_pair in pairs.items():
        selected = np.flatnonzero(
            (y_true != y_pred)
            & np.isin(y_true, list(class_pair))
            & np.isin(y_pred, list(class_pair))
        )
        if len(selected) == 0:
            continue
        confidence = probabilities[selected, y_pred[selected]]
        order = selected[np.argsort(confidence)[::-1]][:10]
        fig, axes = plt.subplots(
            len(order), 1, figsize=(10, max(2.0, 1.5 * len(order))),
            constrained_layout=True, squeeze=False,
        )
        for axis, index in zip(axes[:, 0], order):
            record, sample = int(predictions["records"][index]), int(predictions["samples"][index])
            item_index = find_dataset_index(dataset, record, sample)
            waveform = dataset[item_index][0].squeeze(0).cpu().numpy()
            time_s = (np.arange(len(waveform)) - len(waveform) // 2) / sampling_rate
            axis.plot(time_s, waveform, linewidth=0.75)
            axis.axvline(0, linestyle=":", linewidth=0.8)
            axis.set_ylabel("ECG")
            axis.set_title(
                f"True {LABELS[y_true[index]]}, predicted {LABELS[y_pred[index]]}, "
                f"predicted class confidence {probabilities[index, y_pred[index]]:.3f}, "
                f"record {record}, sample {sample}",
                fontsize=8,
            )
            axis.grid(True, alpha=0.2)
            explanation = (
                f"Model confusion between {LABELS[y_true[index]]} and "
                f"{LABELS[y_pred[index]]}; waveform retained for expert review."
            )
            cases.append({
                "model": family,
                "run_id": row["run_id"],
                "window_s": float(row["window_s"]),
                "pair": pair_name,
                "rank_confidence": float(probabilities[index, y_pred[index]]),
                "true_label": LABELS[y_true[index]],
                "predicted_label": LABELS[y_pred[index]],
                "record": record,
                "sample": sample,
                "review_note": explanation,
            })
        axes[-1, 0].set_xlabel("Time relative to annotated R peak (s)")
        fig.suptitle(
            f"Top {len(order)} confident errors, {family}, {pair_name}. "
            "Exploratory cases, not causal explanations."
        )
        save_figure(fig, output, f"F15_errors_{family}_{pair_name}")
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    config = load_yaml(args.config)
    root = Path(args.results)
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    config["paths"]["results"] = str(root)
    selected_runs = load_selected_runs(root, config)
    if not selected_runs:
        print("F12 to F15 not generated: no measured full MIT-BIH checkpoints.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample_rate = int(config["data"]["mitbih"]["sampling_rate"])
    checkpoints_root = Path(config["paths"]["checkpoints"])
    error_rows = []

    for family in ("bilstm", "transformer", "mamba", "hybrid"):
        if family not in selected_runs:
            continue
        row = selected_runs[family]
        model, dataset, predictions, checkpoint = load_model_for_run(
            family, row, config, args.config, checkpoints_root, device
        )
        print(
            f"Interpretability selection: {family}, {row['run_id']}, "
            f"window={row['window_s']} s, validation macro F1={row['val_macro_f1']:.4f}"
        )
        if family == "hybrid":
            plot_hybrid_gate(model, dataset, predictions, device, output,
                             str(row["run_id"]), sample_rate)
        elif family == "mamba":
            plot_mamba_delta(model, dataset, predictions, device, output, sample_rate)
        elif family == "transformer":
            plot_transformer_attention(
                model, dataset, predictions, device, output, sample_rate
            )
        error_rows.extend(error_case_rows(
            family, row, dataset, predictions, output, sample_rate
        ))

    interpretation_root = root / "interpretability"
    interpretation_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(error_rows).to_csv(
        interpretation_root / "confident_error_cases.csv", index=False
    )
    print(
        f"Interpretability outputs saved to {output}. "
        f"Recorded {len(error_rows)} confident error cases."
    )


if __name__ == "__main__":
    main()
