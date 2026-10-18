from datetime import datetime
from pathlib import Path

import pandas as pd

from lista1.utils import PlotManager


class DataFrameManager(PlotManager):

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        run_dir: str | Path | None = None,
    ) -> None:
        if run_dir is None:
            super().__init__(
                base_dir if base_dir is not None
                else Path(__file__).resolve().parents[1] / "plots"
            )
        else:
            self.run_dir = Path(run_dir)
            self.base_dir = self.run_dir.parent
            self.run_dir.mkdir(parents=True, exist_ok=True)

    def save_dataframe(self, frame: pd.DataFrame, filename: str = "") -> Path:
        """Save without the index; create filename subdirectories as needed."""
        if not filename:
            filename = f"dataframe_{datetime.now().strftime('%H_%M_%S')}.csv"
        rel_path = Path(filename)
        if not rel_path.suffix:
            rel_path = rel_path.with_suffix(".csv")
        output_path = self.run_dir / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
        return output_path
