"""Generate data-backed figures without mixing distinct ECG tasks."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_figure(fig, output: Path, name: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_mitbih_context(runs: pd.DataFrame, output: Path):
    subset = runs.loc[runs["dataset"] == "MIT-BIH"].copy()
    subset = subset.dropna(subset=["test_macro_f1_4"])
    subset = subset.loc[subset["test_macro_f1_4"].astype(str) != ""]
    if subset.empty:
        print("F6 not generated: no measured MIT-BIH four-class macro F1 rows.")
        return
    grouped = subset.groupby(["protocol", "model", "variant", "window_s"])["test_macro_f1_4"].agg(
        ["mean", "std"]
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    groups = list(grouped.groupby(["protocol", "model", "variant"]))
    for index, ((protocol, model, variant), group) in enumerate(groups):
        marker = markers[index % len(markers)]
        group = group.sort_values("window_s")
        ax.errorbar(
            group["window_s"], group["mean"], yerr=group["std"].fillna(0),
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
    if "status" in subset.columns:
        subset = subset.loc[subset["status"] == "completed"]
    valid_oom = ~subset["oom"].astype(str).str.lower().isin(["true", "1"])
    subset = subset.loc[valid_oom].dropna(
        subset=["latency_ms_median", "peak_mem_mb"]
    )
    if subset.empty:
        print("F10 not generated: no complete synthetic efficiency rows.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    group_columns = ["model", "attn_backend", "mamba_impl"]
    for keys, group in subset.groupby(group_columns, dropna=False):
        group = group.sort_values("tokens")
        label = " / ".join(str(value) for value in keys if pd.notna(value))
        axes[0].plot(group["tokens"], group["latency_ms_median"], marker="o", label=label)
        if group["peak_mem_mb"].notna().any():
            axes[1].plot(group["tokens"], group["peak_mem_mb"], marker="s", label=label)
    axes[0].set(
        xscale="log", yscale="log",
        xlabel="Sequence length (tokens)", ylabel="Median latency (ms)",
    )
    axes[1].set(
        xscale="log", yscale="log",
        xlabel="Sequence length (tokens)", ylabel="Peak allocated memory (MB)",
    )
    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Synthetic sequence scaling, backend and device are part of each result")
    save_figure(fig, output, "F10_synthetic_scaling")


def plot_probe(probe: pd.DataFrame, output: Path):
    if probe.empty:
        print("F11 not generated: probe.csv has no measured rows.")
        return
    grouped = probe.groupby(["model", "variant", "d_beats"])["accuracy"].agg(
        ["mean", "std"]
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for marker, ((model, variant), group) in zip(
        markers, grouped.groupby(["model", "variant"])
    ):
        group = group.sort_values("d_beats")
        ax.errorbar(
            group["d_beats"], group["mean"], yerr=group["std"].fillna(0),
            marker=marker, linestyle="-", capsize=3, label=f"{model}, {variant}",
        )
    ax.axhline(0.5, linestyle=":", label="Chance (50%)")
    ax.set(
        xscale="log", xlabel="KEY to QUERY distance (beats)",
        ylabel="Probe accuracy", title="Synthetic exact-recall probe (not a clinical result)",
    )
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(fontsize=8)
    save_figure(fig, output, "F11_recall_probe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    root = Path(args.results)
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    runs_path = root / "runs.csv"
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        if not runs.empty:
            plot_mitbih_context(runs, output)
            if {"dataset", "sampling_rate_hz", "test_auroc"}.issubset(runs.columns):
                plot_ptbxl_resolution(runs, output)
        else:
            print("No measured training runs are available.")
    else:
        print("No runs.csv found.")

    efficiency_path = root / "efficiency.csv"
    if efficiency_path.exists():
        plot_efficiency(pd.read_csv(efficiency_path), output)
    else:
        print("efficiency.csv is missing.")

    probe_path = root / "probe.csv"
    if probe_path.exists():
        plot_probe(pd.read_csv(probe_path), output)
    else:
        print("probe.csv is missing.")


if __name__ == "__main__":
    main()
