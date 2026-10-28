"""Experiment-specific plots saved through lista1's PlotManager."""

import matplotlib.pyplot as plt
import pandas as pd

from lista1.utils import PlotManager


def save_training_history(history: pd.DataFrame, manager: PlotManager):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["training_loss"],
            marker="o" if len(history) == 1 else None)
    ax.set(title="MLP: training loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return manager.save_plot(fig, "plots/training_loss")
