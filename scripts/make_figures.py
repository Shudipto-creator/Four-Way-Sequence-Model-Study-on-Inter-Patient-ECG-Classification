"""Generate data-backed figures. Missing experiment CSVs are never replaced by fake scores."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def save_figure(fig, output: Path, name: str):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    root = Path("results")
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    runs_path, eff_path, probe_path = root / "runs.csv", root / "efficiency.csv", root / "probe.csv"
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        measured = runs.dropna(subset=["test_macro_f1_4"]) if not runs.empty else runs
        if not measured.empty:
            grouped = measured.groupby(["protocol", "model", "window_s"])["test_macro_f1_4"].agg(["mean", "std"]).reset_index()
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            markers = ["o", "s", "^", "D", "v", "P"]
            for marker, (model, group) in zip(markers, grouped.groupby("model")):
                group = group.sort_values("window_s")
                ax.errorbar(group.window_s, group["mean"], yerr=group["std"].fillna(0),
                            marker=marker, linestyle="-", capsize=3, label=model)
            ax.set(xlabel="ECG window duration (s)", ylabel="Macro F1 (N, S, V, F)",
                   title="Inter-patient MIT-BIH performance by context length")
            ax.grid(True, which="major", alpha=0.25)
            ax.legend()
            save_figure(fig, output, "F6_macro_f1_vs_context")
        else:
            print("F6 not generated: no measured test scores in runs.csv.")
    else:
        print("F6 not generated: runs.csv is missing.")

    if eff_path.exists():
        efficiency = pd.read_csv(eff_path)
        valid_oom = ~efficiency["oom"].astype(str).str.lower().isin(["true", "1"])
        subset = efficiency.loc[(efficiency["mode"] == "synthetic") & valid_oom]
        subset = subset.dropna(subset=["latency_ms_median", "peak_mem_mb"])
        if not subset.empty:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            for model, group in subset.groupby("model"):
                group = group.sort_values("tokens")
                axes[0].plot(group.tokens, group.latency_ms_median, marker="o", label=model)
                axes[1].plot(group.tokens, group.peak_mem_mb, marker="s", label=model)
            axes[0].set(xscale="log", yscale="log", xlabel="Sequence length (tokens)", ylabel="Median latency (ms)")
            axes[1].set(xscale="log", yscale="log", xlabel="Sequence length (tokens)", ylabel="Peak allocated memory (MB)")
            for ax in axes:
                ax.grid(True, which="both", alpha=0.25)
                ax.legend()
            fig.suptitle("Synthetic sequence-length scaling, backend and device must be reported")
            save_figure(fig, output, "F10_synthetic_scaling")
        else:
            print("F10 not generated: no complete synthetic efficiency rows.")
    else:
        print("F10 not generated: efficiency.csv is missing.")

    if probe_path.exists():
        probe = pd.read_csv(probe_path)
        if not probe.empty:
            grouped = probe.groupby(["model", "d_beats"])["accuracy"].agg(["mean", "std"]).reset_index()
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            for marker, (model, group) in zip(["o", "s", "^", "D", "v"], grouped.groupby("model")):
                group = group.sort_values("d_beats")
                ax.errorbar(group.d_beats, group["mean"], yerr=group["std"].fillna(0),
                            marker=marker, linestyle="-", capsize=3, label=model)
            ax.axhline(0.5, linestyle=":", label="Chance (50%)")
            ax.set(xscale="log", xlabel="KEY to QUERY distance (beats)", ylabel="Probe accuracy",
                   title="Synthetic exact-recall probe (not a clinical result)")
            ax.grid(True, which="major", alpha=0.25)
            ax.legend()
            save_figure(fig, output, "F11_recall_probe")
        else:
            print("F11 not generated: probe.csv has no measured rows.")
    else:
        print("F11 not generated: probe.csv is missing.")

if __name__ == "__main__":
    main()
