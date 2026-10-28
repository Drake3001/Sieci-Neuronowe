"""Experiment-specific plots saved through lista1's PlotManager."""

import matplotlib.pyplot as plt
import pandas as pd

from lista1.utils import PlotManager


METRICS = {
    "training_loss": "Training loss", "f1": "F1",
    "recall": "Recall", "precision": "Precision",
}
GROUP_TITLES = {
    "width": "Hidden layer width", "normalization": "Feature standardization",
    "depth": "Hidden layer count", "models_normalized": "Models: standardized data",
    "models_raw": "Models: raw data",
}


def _draw_curves(ax, metric, summary, history, losses, colors):
    source = losses if metric == "training_loss" else history
    for row in summary.itertuples():
        selected = source.loc[source["run_id"] == row.run_id]
        label = row.run_name + (" [failed]" if row.status == "failed" else "")
        ax.plot(selected["epoch"], selected[metric], label=label,
                color=colors[row.run_id],
                linestyle="--" if row.model_type == "logistic" else "-",
                marker="o" if len(selected) == 1 else None)
    ax.set(xlabel="Epoch", ylabel=METRICS[metric])
    if metric != "training_loss":
        ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)


def _save_dashboard(summary, history, losses, manager, filename, title, colors):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric in zip(axes.flat, METRICS):
        _draw_curves(ax, metric, summary, history, losses, colors)
        ax.set_title(METRICS[metric])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04 + 0.025 * len(summary), 1, 0.96))
    return manager.save_plot(fig, filename)


def save_group_plots(group_id, summary, history, losses, manager, colors):
    """Dashboard, separate curves and final bars for one controlled group."""
    title = GROUP_TITLES.get(group_id, group_id)
    folder = f"groups/{group_id}/plots"
    paths = [_save_dashboard(summary, history, losses, manager,
                             f"{folder}/dashboard", title, colors)]
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(10, 6))
        _draw_curves(ax, metric, summary, history, losses, colors)
        ax.set_title(f"{title}: {METRICS[metric]}")
        ax.legend(fontsize=9)
        fig.tight_layout()
        paths.append(manager.save_plot(fig, f"{folder}/{metric}"))
    for metric in ("f1", "recall", "precision"):
        fig, ax = plt.subplots(figsize=(10, 6))
        for index, row in enumerate(summary.itertuples()):
            value = getattr(row, metric)
            if row.status == "completed":
                bars = ax.bar(index, value, color=colors[row.run_id])
                ax.bar_label(bars, labels=[f"{value:.3f}"], padding=4)
            else:
                ax.text(index, 0.05, "failed", ha="center")
        labels = [name.replace(", ", "\n") for name in summary["run_name"]]
        ax.set_xticks(range(len(summary)), labels)
        ax.set(title=f"{title}: final {METRICS[metric]}",
               ylabel=METRICS[metric], ylim=(0, 1.08))
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        paths.append(manager.save_plot(fig, f"{folder}/final_{metric}"))
    return paths


def save_run_dashboard(summary, history, losses, manager, colors):
    row = summary.iloc[0]
    return _save_dashboard(
        summary, history, losses, manager, f"runs/{row['run_id']}/dashboard",
        row["run_name"] + (" [failed]" if row["status"] == "failed" else ""), colors,
    )


def save_training_history(history: pd.DataFrame, manager: PlotManager):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["training_loss"],
            marker="o" if len(history) == 1 else None)
    ax.set(title="MLP: training loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return manager.save_plot(fig, "plots/training_loss")
