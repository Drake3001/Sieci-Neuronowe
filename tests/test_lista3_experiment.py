from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lista3.run_test import run_test


class ExperimentOutputTests(unittest.TestCase):
    def test_saves_csv_and_plot_in_separate_run_directories(self):
        rng = np.random.default_rng(42)
        data = (
            rng.normal(size=(3, 8)), rng.normal(size=(3, 4)),
            np.array([[0., 1., 0., 1., 0., 1., 0., 1.]]),
            np.array([[0., 1., 0., 1.]]),
        )
        with TemporaryDirectory() as output_dir, patch(
            "lista3.experiments.run.prepare_data", return_value=data,
        ), redirect_stdout(StringIO()):
            directories = []
            figures_before = plt.get_fignums()
            for epochs in (0, 5):
                summary, history, run_dir = run_test(
                    epoch_count=epochs, output_dir=output_dir,
                )
                directories.append(run_dir)
                self.assertEqual(run_dir.parent, Path(output_dir))
                pd.testing.assert_frame_equal(
                    pd.read_csv(run_dir / "summary.csv", keep_default_na=False),
                    summary.fillna(""), check_dtype=False,
                )
                pd.testing.assert_frame_equal(
                    pd.read_csv(run_dir / "history.csv"), history,
                )
                self.assertEqual(history["epoch"].tolist(), list(range(epochs + 1)))
                plot = plt.imread(run_dir / "plots" / "training_loss.png")
                self.assertGreater(plot.shape[0], 100)
                self.assertGreater(plot.shape[1], 100)
            self.assertNotEqual(*directories)
            self.assertEqual(plt.get_fignums(), figures_before)


if __name__ == "__main__":
    unittest.main()
