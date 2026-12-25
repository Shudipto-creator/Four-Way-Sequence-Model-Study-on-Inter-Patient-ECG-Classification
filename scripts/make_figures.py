"""Generate data-backed figures without mixing distinct ECG tasks."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from ecgstudy.data.windows import extract_centered_window
from ecgstudy.utils import load_yaml, validate_artifact_revision


def save_figure(fig, output: Path, name: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_pipeline(output: Path):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")
    items = [
        (0.3, 1.45, 1.7, 1.1, "PhysioNet ECG\nMIT-BIH + PTB-XL"),
        (2.5, 1.45, 1.7, 1.1, "Record level\nsplit and filtering"),
        (4.7, 1.45, 1.7, 1.1, "Shared patch stem\nand readout"),
        (6.9, 1.45, 1.7, 1.1, "BiLSTM, Transformer\nMamba, Hybrid"),
        (9.1, 1.45, 1.7, 1.1, "Validation selection\nand final evaluation"),
    ]
    for x, y, width, height, label in items:
        patch = FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.08",
            linewidth=1.3, facecolor="#eef4f1", edgecolor="#294d3b",
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9)
    for left, right in zip(items[:-1], items[1:]):
        ax.add_patch(FancyArrowPatch(
            (left[0] + left[2] + 0.05, 2.0), (right[0] - 0.05, 2.0),
            arrowstyle="->", mutation_scale=12, linewidth=1.2, color="#33483c",
        ))
    ax.text(5.9, 3.35, "Patient independent evaluation and reproducible experiment ledger",
            ha="center", va="center", fontsize=11, weight="bold")
    ax.text(5.9, 0.55, "Separate diagnostic probe and efficiency sweep, neither treated as clinical accuracy",
            ha="center", va="center", fontsize=9)
    save_figure(fig, output, "F1_study_pipeline")


def plot_data_distribution(index_path: Path, output: Path):
    if not index_path.is_file():
        print("F2 not generated: strict subject MIT-BIH index is missing.")
        return
    frame = pd.read_csv(index_path)
    support = pd.crosstab(frame["split"], frame["label"]).reindex(
        index=["train", "validation", "test"], columns=["N", "S", "V", "F", "Q"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    support.plot(kind="bar", ax=ax, logy=True, rot=0)
    ax.set(xlabel="Patient disjoint split", ylabel="Annotated beats (log scale)",
           title="MIT-BIH AAMI class support by split")
    ax.legend(title="AAMI class", ncol=5, fontsize=8)
    ax.grid(True, axis="y", which="major", alpha=0.25)
    save_figure(fig, output, "F2_class_distribution")


def plot_example_windows(index_path: Path, signal_dir: Path, sampling_rate: int, output: Path):
    if not index_path.is_file() or not signal_dir.is_dir():
        print("F3 not generated: processed MIT-BIH signals are missing.")
        return
    frame = pd.read_csv(index_path)
    candidate = frame.loc[(frame["split"] == "train") & (frame["label"] == "N")]
    if candidate.empty:
        print("F3 not generated: no training N beat is indexed.")
        return
    row = candidate.iloc[0]
    signal = np.load(signal_dir / f"{int(row['record']):03d}.npy", mmap_mode="r")
    lengths = [0.8, 3.0, 6.0, 12.0]
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), constrained_layout=True)
    for ax, duration in zip(axes, lengths):
        length = int(round(duration * sampling_rate))
        window = extract_centered_window(signal, int(row["sample"]), length)
        time_s = (np.arange(length) - length // 2) / sampling_rate
        ax.plot(time_s, window, linewidth=0.8)
        ax.axvline(0.0, linestyle="--", linewidth=1.0, label="Annotated R peak")
        ax.set(xlabel="Time relative to R peak (s)", ylabel="Normalized ECG",
               title=f"{duration:g} second window")
        ax.grid(True, alpha=0.2)
    save_figure(fig, output, "F3_example_context_windows")


def plot_architectures(output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    architectures = [
        ("BiLSTM", ["Shared patch stem", "Bidirectional LSTM", "Projection", "Center + global readout", "Classifier"]),
        ("Transformer", ["Shared patch stem", "Sinusoidal positions", "4 pre norm attention blocks", "Center + global readout", "Classifier"]),
        ("Mamba", ["Shared patch stem", "Forward Mamba", "Reverse Mamba", "Center + global readout", "Classifier"]),
        ("Gated hybrid", ["Shared patch stem", "BiMamba path", "Local attention + pooled summaries", "Per token gate and residual norm", "Center + global readout", "Classifier"]),
    ]
    for ax, (title, labels) in zip(axes.flat, architectures):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, len(labels) + 1)
        ax.axis("off")
        ax.set_title(title, fontsize=11, weight="bold")
        y_positions = np.linspace(len(labels), 1, len(labels))
        for index, (label, y) in enumerate(zip(labels, y_positions)):
            patch = FancyBboxPatch(
                (1.0, y - 0.32), 8.0, 0.58, boxstyle="round,pad=0.04",
                linewidth=1.0, facecolor="#f2f5f2", edgecolor="#3b5745",
            )
            ax.add_patch(patch)
            ax.text(5.0, y - 0.03, label, ha="center", va="center", fontsize=8.5)
            if index < len(labels) - 1:
                ax.add_patch(FancyArrowPatch(
                    (5.0, y - 0.37), (5.0, y_positions[index + 1] + 0.31),
                    arrowstyle="->", mutation_scale=9, linewidth=0.8,
                ))
    save_figure(fig, output, "F4_model_architectures")


def plot_training_curves(runs: pd.DataFrame, results_root: Path, output: Path):
    if runs.empty:
        print("F5 not generated: no run ledger.")
        return
    subset = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"] == "full")
    ].copy()
    if subset.empty:
        print("F5 not generated: no MIT-BIH full runs.")
        return
    available_windows = sorted(subset["window_s"].dropna().unique())
    chosen_window = 3.0 if 3.0 in available_windows else available_windows[0]
    subset = subset.loc[subset["window_s"] == chosen_window]
    if "seed" in subset:
        subset = subset.sort_values("seed").drop_duplicates("model")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    plotted = 0
    for _, row in subset.iterrows():
        path = results_root / "history" / f"{row['run_id']}.csv"
        if not path.is_file():
            continue
        history = pd.read_csv(path)
        if not {"epoch", "train_loss", "val_loss"}.issubset(history.columns):
            continue
        axes[0].plot(history["epoch"], history["train_loss"], label=f"{row['model']} train")
        axes[0].plot(history["epoch"], history["val_loss"], linestyle="--", label=f"{row['model']} val")
        if "val_macro_f1" in history:
            axes[1].plot(history["epoch"], history["val_macro_f1"], label=str(row["model"]))
        plotted += 1
    if not plotted:
        print("F5 not generated: no training history files are available.")
        plt.close(fig)
        return
    axes[0].set(xlabel="Epoch", ylabel="Weighted cross entropy", title="Training and validation loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation macro F1", title="Validation model selection")
    for ax in axes:
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle(f"MIT-BIH training curves at {chosen_window:g} seconds")
    save_figure(fig, output, "F5_training_curves")


def plot_context_class_gains(runs: pd.DataFrame, results_root: Path, output: Path):
    required = {"dataset", "variant", "model", "window_s", "f1_S", "f1_V", "f1_F"}
    if runs.empty or not required.issubset(runs.columns):
        print("F7 not generated: per class MIT-BIH metrics are missing.")
        return
    subset = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"] == "full")
        & (runs["window_s"].isin([0.8, 12.0]))
    ].copy()
    if subset.empty or not {0.8, 12.0}.issubset(set(subset["window_s"])):
        print("F7 not generated: both 0.8 and 12 second runs are required.")
        return
    gains_path = results_root / "statistics" / "context_class_gain_seed_averaged.csv"
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if gains_path.is_file():
        gain_rows = pd.read_csv(gains_path)
        gain_rows = gain_rows.loc[
            (gain_rows["short_window_s"] == 0.8)
            & (gain_rows["long_window_s"] == 12.0)
        ].copy()
        if gain_rows.empty:
            print("F7 not generated: no bootstrapped 0.8 to 12 second class gains.")
            return
        pivot = gain_rows.pivot(index="model", columns="class", values="difference")
        low = gain_rows.pivot(index="model", columns="class", values="ci_low")
        high = gain_rows.pivot(index="model", columns="class", values="ci_high")
        classes = [name for name in ("S", "V", "F") if name in pivot.columns]
        pivot, low, high = (
            table.reindex(columns=classes) for table in (pivot, low, high)
        )
        x = np.arange(len(pivot.index))
        width = 0.22
        for index, label in enumerate(classes):
            means = pivot[label].to_numpy(dtype=float)
            errors = np.vstack([
                np.maximum(0.0, means - low[label].to_numpy(dtype=float)),
                np.maximum(0.0, high[label].to_numpy(dtype=float) - means),
            ])
            ax.bar(
                x + (index - (len(classes) - 1) / 2) * width,
                means, width, yerr=errors, capsize=3, label=label,
            )
        ax.set_xticks(x, pivot.index, rotation=20)
    else:
        values = []
        for model_name, group in subset.groupby("model"):
            for label in ("S", "V", "F"):
                column = f"f1_{label}"
                means = {}
                for window in (0.8, 12.0):
                    selected = pd.to_numeric(
                        group.loc[group["window_s"] == window, column], errors="coerce"
                    ).dropna()
                    if len(selected):
                        means[window] = float(selected.mean())
                if set(means) == {0.8, 12.0}:
                    values.append({"model": model_name, "class": label,
                                   "gain": means[12.0] - means[0.8]})
        summary = pd.DataFrame(values)
        if summary.empty:
            print("F7 not generated: per class context values are missing.")
            return
        pivot = summary.pivot(index="model", columns="class", values="gain")
        pivot.plot(kind="bar", ax=ax)
        ax.set_xticklabels(pivot.index, rotation=20)
    ax.axhline(0.0, linestyle=":", linewidth=1)
    ax.set(xlabel="Model", ylabel="Change in class F1 (12 s minus 0.8 s)",
           title="Class specific context gain, with patient cluster intervals when available")
    ax.legend(title="AAMI class")
    ax.grid(True, axis="y", alpha=0.2)
    save_figure(fig, output, "F7_class_context_gain")


def plot_confusion_matrices(runs: pd.DataFrame, results_root: Path, output: Path):
    if runs.empty:
        print("F8 not generated: no run ledger.")
        return
    from sklearn.metrics import confusion_matrix
    subset = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"] == "full")
    ].copy()
    if subset.empty:
        print("F8 not generated: no full MIT-BIH runs.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    labels = ["N", "S", "V", "F", "Q"]
    drawn = 0
    for ax, (model_name, group) in zip(axes.flat, subset.groupby("model")):
        group = group.copy()
        group["val_macro_f1"] = pd.to_numeric(group["val_macro_f1"], errors="coerce")
        mean_val = group.groupby("window_s")["val_macro_f1"].mean().dropna()
        if mean_val.empty:
            ax.axis("off")
            continue
        best_window = float(mean_val.idxmax())
        selected = group.loc[group["window_s"] == best_window]
        matrices = []
        for _, row in selected.iterrows():
            prediction_path = results_root / "preds" / f"{row['run_id']}.npz"
            if not prediction_path.is_file():
                continue
            with np.load(prediction_path, allow_pickle=False) as archive:
                y_true, y_pred = archive["y_true"], archive["y_pred"]
            matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4]).astype(float)
            totals = matrix.sum(axis=1, keepdims=True)
            matrices.append(np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0))
        if not matrices:
            ax.axis("off")
            continue
        image = ax.imshow(np.mean(matrices, axis=0), vmin=0, vmax=1, cmap="Greens")
        ax.set(
            title=f"{model_name}, {best_window:g} s",
            xlabel="Predicted class", ylabel="True class",
            xticks=np.arange(5), yticks=np.arange(5),
            xticklabels=labels, yticklabels=labels,
        )
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{np.mean(matrices, axis=0)[i, j]:.2f}",
                        ha="center", va="center", fontsize=7)
        drawn += 1
    if not drawn:
        print("F8 not generated: saved prediction arrays are missing.")
        plt.close(fig)
        return
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="Mean row normalized recall")
    save_figure(fig, output, "F8_confusion_matrices")


def plot_real_efficiency(results_root: Path, sampling_rate: int, output: Path):
    path = results_root / "efficiency.csv"
    if not path.is_file():
        print("F9 not generated: efficiency.csv is missing.")
        return
    frame = pd.read_csv(path)
    frame = frame.loc[frame["mode"] == "real"].copy()
    if "status" in frame:
        frame = frame.loc[frame["status"] == "completed"]
    if frame.empty:
        print("F9 not generated: no completed real window measurements.")
        return
    frame["window_s"] = pd.to_numeric(frame["length_samples"], errors="coerce") / sampling_rate
    for field in ("latency_ms_median", "peak_mem_mb"):
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for (model, backend, batch), group in frame.groupby(
        ["model", "attn_backend", "batch"], dropna=False
    ):
        group = group.sort_values("window_s")
        label = f"{model}, {backend}, batch {batch}"
        axes[0].plot(group["window_s"], group["latency_ms_median"], marker="o", label=label)
        if group["peak_mem_mb"].notna().any():
            axes[1].plot(group["window_s"], group["peak_mem_mb"], marker="s", label=label)
    axes[0].set(xlabel="Window duration (s)", ylabel="Median inference latency (ms)",
                title="Real ECG inference latency")
    axes[1].set(xlabel="Window duration (s)", ylabel="Peak allocated memory (MB)",
                title="Real ECG inference memory")
    for ax in axes:
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=6)
    save_figure(fig, output, "F9_real_efficiency")


def plot_hybrid_ablations(runs: pd.DataFrame, output: Path):
    required = {"dataset", "model", "variant", "window_s", "test_macro_f1_4"}
    if runs.empty or not required.issubset(runs.columns):
        print("F16 not generated: hybrid ablation metrics are missing.")
        return
    subset = runs.loc[
        (runs["dataset"] == "MIT-BIH") &
        (runs["model"].astype(str).str.contains("Hybrid", case=False, na=False)) &
        (runs["window_s"] == 3.0)
    ].copy()
    subset["test_macro_f1_4"] = pd.to_numeric(subset["test_macro_f1_4"], errors="coerce")
    summary = subset.groupby("variant")["test_macro_f1_4"].agg(["mean", "std", "count"]).dropna()
    if summary.empty:
        print("F16 not generated: no completed 3 second hybrid variants.")
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(summary.index, summary["mean"], yerr=summary["std"].fillna(0), capsize=3)
    ax.set(xlabel="Hybrid variant", ylabel="MIT-BIH macro F1 (N, S, V, F)",
           title="Hybrid ablation study at 3 seconds")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.2)
    save_figure(fig, output, "F16_hybrid_ablations")


def plot_mitbih_context(runs: pd.DataFrame, output: Path):
    subset = runs.loc[
        (runs["dataset"] == "MIT-BIH") & (runs["variant"].astype(str) == "full")
    ].copy()
    subset = subset.dropna(subset=["test_macro_f1_4"])
    subset = subset.loc[subset["test_macro_f1_4"].astype(str) != ""]
    if subset.empty:
        print("F6 not generated: no measured MIT-BIH four-class macro F1 rows.")
        return
    grouped = subset.groupby(["protocol", "model", "variant", "window_s"])["test_macro_f1_4"].agg(
        ["mean", "std"]
    ).reset_index()
    ci_path = output.parent / "statistics" / "macro_f1_seed_averaged_ci.csv"
    if ci_path.is_file():
        ci = pd.read_csv(ci_path)
        grouped = grouped.merge(
            ci[["protocol", "model", "window_s", "ci_low", "ci_high"]],
            on=["protocol", "model", "window_s"], how="left",
        )
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    groups = list(grouped.groupby(["protocol", "model", "variant"]))
    for index, ((protocol, model, variant), group) in enumerate(groups):
        marker = markers[index % len(markers)]
        group = group.sort_values("window_s")
        means = group["mean"].to_numpy(dtype=float)
        if {"ci_low", "ci_high"}.issubset(group.columns) and group["ci_low"].notna().all():
            errors = np.vstack([
                np.maximum(0.0, means - group["ci_low"].to_numpy(dtype=float)),
                np.maximum(0.0, group["ci_high"].to_numpy(dtype=float) - means),
            ])
        else:
            errors = group["std"].fillna(0).to_numpy(dtype=float)
        ax.errorbar(
            group["window_s"], means, yerr=errors,
            marker=marker, linestyle="-", capsize=3, label=f"{model}, {variant}, {protocol}",
        )
    ax.set(
        xlabel="ECG window duration (s)",
        ylabel="Macro F1 (N, S, V, F)",
        title="MIT-BIH inter-patient performance by context length",
    )
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, output, "F6_macro_f1_vs_context")


def plot_ptbxl_resolution(runs: pd.DataFrame, output: Path):
    subset = runs.loc[runs["dataset"] == "PTB-XL"].copy()
    subset = subset.dropna(subset=["test_auroc"])
    if subset.empty:
        print("F7 not generated: no measured PTB-XL AUROC rows.")
        return
    grouped = subset.groupby(["model", "sampling_rate_hz"])["test_auroc"].agg(
        ["mean", "std"]
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    markers = ["o", "s", "^", "D", "v"]
    for marker, (model, group) in zip(markers, grouped.groupby("model")):
        group = group.sort_values("sampling_rate_hz")
        ax.errorbar(
            group["sampling_rate_hz"], group["mean"], yerr=group["std"].fillna(0),
            marker=marker, linestyle="-", capsize=3, label=model,
        )
    ax.set(
        xlabel="Sampling rate (Hz), duration fixed at 10 s",
        ylabel="Macro AUROC",
        title="PTB-XL diagnostic performance by sampling resolution",
    )
    ax.set_xticks([100, 500])
    ax.grid(True, which="major", alpha=0.25)
    ax.legend()
    save_figure(fig, output, "F17_ptbxl_resolution")


def plot_efficiency(efficiency: pd.DataFrame, output: Path):
    subset = efficiency.loc[efficiency["mode"] == "synthetic"].copy()
    if subset.empty:
        print("F10 not generated: no synthetic efficiency rows.")
        return
    if "status" in subset.columns:
        completed = subset.loc[subset["status"] == "completed"].copy()
    else:
        completed = subset.copy()
    oom_rows = subset.loc[
        subset["oom"].astype(str).str.lower().isin(["true", "1"])
        | subset.get("status", pd.Series("", index=subset.index)).astype(str).eq("oom")
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    group_columns = ["model", "attn_backend", "mamba_impl", "gpu", "batch"]
    measurements = [
        ("latency_ms_median", "Median latency (ms)"),
        ("peak_mem_mb", "Peak allocated memory (MB)"),
    ]
    for keys, group in completed.groupby(group_columns, dropna=False):
        label = " / ".join(str(value) for value in keys if pd.notna(value))
        for ax, (field, ylabel) in zip(axes, measurements):
            if field not in group:
                continue
            values = pd.to_numeric(group[field], errors="coerce")
            valid = group.loc[np.isfinite(values) & (values > 0)].copy()
            if valid.empty:
                continue
            valid[field] = pd.to_numeric(valid[field], errors="coerce")
            by_length = valid.groupby("tokens", as_index=False)[field].median().sort_values("tokens")
            ax.plot(by_length["tokens"], by_length[field], marker="o", label=label)

    for ax, (field, ylabel) in zip(axes, measurements):
        oom = oom_rows.dropna(subset=["tokens"])
        if not oom.empty:
            lower, upper = ax.get_ylim()
            marker_y = upper * 1.12 if upper > 0 else 1.0
            ax.scatter(
                oom["tokens"], np.full(len(oom), marker_y),
                marker="X", s=45, label="OOM (vertical position is display only)",
            )
            ax.set_ylim(lower, marker_y * 1.15)
        ax.set(
            xscale="log", yscale="log",
            xlabel="Sequence length (tokens)", ylabel=ylabel,
        )
        ax.grid(True, which="both", alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=6)
    fig.suptitle(
        "Synthetic sequence scaling. OOM markers show the sequence length only; "
        "their vertical position is not a measured value."
    )
    save_figure(fig, output, "F10_synthetic_scaling")

def plot_probe(probe: pd.DataFrame, output: Path):
    if probe.empty:
        print("F11 not generated: no seed averaged probe intervals.")
        return
    required = {"model", "variant", "d_beats", "estimate", "ci_low", "ci_high"}
    if not required.issubset(probe.columns):
        print("F11 not generated: probe interval file lacks required fields.")
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for marker, ((model, variant), group) in zip(
        markers, probe.groupby(["model", "variant"])
    ):
        group = group.sort_values("d_beats")
        estimate = group["estimate"].to_numpy(dtype=float)
        errors = np.vstack([
            np.maximum(0.0, estimate - group["ci_low"].to_numpy(dtype=float)),
            np.maximum(0.0, group["ci_high"].to_numpy(dtype=float) - estimate),
        ])
        ax.errorbar(
            group["d_beats"], estimate, yerr=errors,
            marker=marker, linestyle="-", capsize=3, label=f"{model}, {variant}",
        )
    ax.axhline(0.5, linestyle=":", label="Chance (50%)")
    ax.set(
        xscale="log", xlabel="KEY to QUERY distance (beats)",
        ylabel="Probe accuracy",
        title="Synthetic exact-recall probe, two-way patient confidence intervals",
    )
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, output, "F11_recall_probe")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    root = Path(args.results)
    config = load_yaml(args.config)
    processed = Path(config["paths"]["processed_data"])
    protocol = config.get("protocol", "strict_subject")
    index_path = processed / f"mitbih_index_{protocol}.csv"
    signal_dir = processed / "signals"
    sample_rate = int(config["data"]["mitbih"]["sampling_rate"])
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plot_pipeline(output)
    plot_architectures(output)
    plot_data_distribution(index_path, output)
    plot_example_windows(index_path, signal_dir, sample_rate, output)

    runs_path = root / "runs.csv"
    runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
    validate_artifact_revision(runs, "figure run ledger")
    if not runs.empty:
        plot_training_curves(runs, root, output)
        plot_mitbih_context(runs, output)
        plot_context_class_gains(runs, root, output)
        plot_confusion_matrices(runs, root, output)
        plot_hybrid_ablations(runs, output)
        if {"dataset", "sampling_rate_hz", "test_auroc"}.issubset(runs.columns):
            plot_ptbxl_resolution(runs, output)
    else:
        print("No measured training runs are available.")

    efficiency_path = root / "efficiency.csv"
    if efficiency_path.exists():
        efficiency = pd.read_csv(efficiency_path)
        validate_artifact_revision(efficiency, "figure efficiency ledger")
        plot_efficiency(efficiency, output)
        plot_real_efficiency(root, sample_rate, output)
    else:
        print("efficiency.csv is missing.")

    probe_ci_path = root / "statistics" / "probe_accuracy_seed_averaged.csv"
    if probe_ci_path.exists():
        probe_ci = pd.read_csv(probe_ci_path)
        validate_artifact_revision(probe_ci, "figure probe statistics")
        plot_probe(probe_ci, output)
    else:
        print("F11 not generated: seed averaged probe confidence intervals are missing.")


if __name__ == "__main__":
    main()
