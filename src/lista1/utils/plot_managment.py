from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo


class PlotManager:
    """Manage a folder of saved plots generated during a run."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(__file__).resolve().parent.parent / "plots"
        )
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = self._create_run_directory()

    def _create_run_directory(self) -> Path:
        timestamp = datetime.now().strftime("%m:%d_%H_%M")
        if os.name == "nt":
            timestamp = timestamp.replace(":", "-")

        run_dir = self.base_dir / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def save_plot(self, plot: Any, filename: str, extension: str = "png") -> Path:
        """Save a seaborn or matplotlib plot to the current timestamped folder, supporting subdirectories."""
        if not filename:
            filename = f"plot_{datetime.now().strftime('%H_%M_%S')}.{extension}"

        rel_path = Path(filename)
        if not rel_path.suffix:
            rel_path = rel_path.with_suffix(f".{extension}")

        output_path = self.run_dir / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig = self._resolve_figure(plot)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        return output_path

    @staticmethod
    def _resolve_figure(plot: Any) -> matplotlib.figure.Figure:
        if isinstance(plot, matplotlib.figure.Figure):
            return plot

        if hasattr(plot, "figure"):
            return plot.figure

        raise TypeError(
            "Expected a matplotlib Figure or a plot object with a .figure attribute, such as a seaborn Axes object."
        )


if __name__ == "__main__":
    manager = PlotManager()
    ax = sns.histplot(pd.DataFrame({"value": [1, 2, 3, 4, 5]}))
    save_path = manager.save_plot(ax, "example_histogram")
    print(f"Saved plot to: {save_path}")
