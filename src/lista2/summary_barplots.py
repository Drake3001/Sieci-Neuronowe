"""Generate final-metric barplots from summary.csv without retraining."""

import argparse
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from lista1.utils import PlotManager


def plot_summary(summary_path, output_dir=None, *, exclude_baseline=False, full_scale=False) -> list[Path]:
    """Save three PNGs in a timestamped folder; return their paths."""
    summary_path = Path(summary_path)
    frame = pd.read_csv(summary_path)
    metrics = {"f1": "F-score", "precision": "Precision", "recall": "Recall"}
    missing = {"run_name", *metrics} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing summary columns: {', '.join(sorted(missing))}")
    if exclude_baseline:
        if "is_baseline" not in frame:
            raise ValueError("Excluding the baseline requires an is_baseline column")
        frame = frame.loc[~frame["is_baseline"].astype(str).str.lower().isin(["true", "1"])]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError("The summary contains no runs to plot")
    for metric in metrics:
        frame[metric] = pd.to_numeric(frame[metric], errors="raise")
        values = frame[metric].to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{metric} must contain finite values between 0 and 1")

    labels = frame["run_name"].astype(str)
    if "group" in frame and frame["group"].nunique() > 1:
        labels = frame["group"].astype(str) + ": " + labels
    title = str(frame.iloc[0]["group"]) if "group" in frame and frame["group"].nunique() == 1 else summary_path.stem
    manager = PlotManager(output_dir if output_dir is not None else summary_path.parent / "barplots")
    sns.set_theme(style="whitegrid")
    paths = []
    for metric, metric_title in metrics.items():
        values = frame[metric]
        fig, ax = plt.subplots(figsize=(max(8, len(frame) * 1.4), 6))
        sns.barplot(x=np.arange(len(frame)), y=values.to_numpy(), errorbar=None,
                    color=sns.color_palette("deep")[0], ax=ax)
        ax.set_xticks(range(len(frame)), [fill(label, 22) for label in labels], rotation=25, ha="right")
        if full_scale:
            lower, upper = 0.0, 1.05
        else:
            padding = max(float(values.max() - values.min()) * 0.2, 0.005)
            lower = max(0, float(values.min()) - padding)
            upper = min(1.05, float(values.max()) + padding * 2)
        ax.set_ylim(lower, upper)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.bar_label(ax.containers[0], labels=[f"{value:.3f}" for value in values], padding=4)
        ax.set(title=f"{title}: final {metric_title}", xlabel="Stop condition", ylabel=metric_title)
        paths.append(manager.save_plot(fig, f"{metric}_barplot"))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_path", type=Path, help="Path to summary.csv")
    parser.add_argument("--output-dir", type=Path, help="Root directory for timestamped outputs")
    parser.add_argument("--exclude-baseline", action="store_true", help="Omit shared baseline rows")
    parser.add_argument("--full-scale", action="store_true", help="Use metric axes starting at zero")
    args = parser.parse_args()
    try:
        paths = plot_summary(args.summary_path, args.output_dir,
                             exclude_baseline=args.exclude_baseline, full_scale=args.full_scale)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
