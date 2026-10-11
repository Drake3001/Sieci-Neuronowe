import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lista2 import run_test
from lista2.reg_log import predict
from lista2.run_test import ExperimentConfig, Initialization, StoppingSettings


class GroupExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.x_train = pd.DataFrame({"x": [-2., -1., 1., 2.], "x2": [-1., 0., 0., 1.]})
        cls.x_test = pd.DataFrame({"x": [-1.5, 1.5], "x2": [-0.5, 0.5]})
        cls.y_train = pd.DataFrame({"target": [0, 0, 1, 1]})
        cls.y_test = np.array([0, 1])
        cls.data = (cls.x_train, cls.x_test, cls.y_train, cls.y_test)
        cls.baseline = ExperimentConfig(
            alfa=0.1, initialization=Initialization(0.2, -0.1),
            stopping=StoppingSettings(20, "epochs", 0.002),
        )
        cls.vector = np.array([0.3, -0.2])
        cls.groups = {
            "../Mixed settings": {
                "run1": {"alfa": 0.2, "initial_w": cls.vector},
                "run2": {"initial_b": 1.0},
                "defaults": {},
            },
            "Stopping": {
                "run1": {"epoch_count": 0},
                "Baseline": {"stop_condition": "convergence", "tolerance": 1.0},
            },
        }
        with patch.object(run_test, "_prepare_data", return_value=cls.data), patch.object(
            run_test, "run_reg_log", wraps=run_test.run_reg_log
        ) as trainer:
            cls.summary, cls.history, cls.run_dir = run_test.run_tests(
                cls.groups, baseline=cls.baseline, output_dir=cls.root,
            )
            cls.training_count = trainer.call_count

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_mixed_overrides_inherit_independently(self):
        rows = self.summary.loc[~self.summary.is_baseline].reset_index(drop=True)
        self.assertEqual(rows.loc[0, "alfa"], 0.2)
        self.assertEqual(rows.loc[0, "initial_w"], [0.3, -0.2])
        self.assertEqual(rows.loc[0, "initial_b"], -0.1)
        self.assertEqual(rows.loc[1, "initial_w"], [0.2, 0.2])
        self.assertEqual(rows.loc[1, "initial_b"], 1.0)
        self.assertEqual(rows.loc[1, "alfa"], 0.1)
        self.assertEqual(rows.loc[2, "initial_b"], -0.1)
        self.assertEqual(rows.loc[2, "initial_w"], [0.2, 0.2])
        self.assertTrue((rows.loc[:2, "requested_epochs"] == 20).all())
        self.assertEqual(rows.loc[3, "stop_condition"], "epochs")
        self.assertEqual(rows.loc[3, "tolerance"], 0.002)
        self.assertEqual(rows.loc[4, "requested_epochs"], 20)
        np.testing.assert_array_equal(self.vector, [0.3, -0.2])
        self.assertEqual(self.baseline.initialization.initial_w, 0.2)

    def test_baseline_once_and_group_run_order(self):
        self.assertEqual(self.training_count, 6)
        baseline = self.summary.loc[self.summary.is_baseline]
        self.assertEqual(len(baseline), 2)
        self.assertEqual(baseline.run_id.nunique(), 1)
        self.assertEqual(baseline.training_seconds.nunique(), 1)
        self.assertEqual(baseline.final_w.iloc[0], baseline.final_w.iloc[1])
        named = self.summary.loc[~self.summary.is_baseline]
        self.assertTrue(named.run_id.is_unique)
        self.assertEqual(self.summary.group.drop_duplicates().tolist(), list(self.groups))
        for group, runs in self.groups.items():
            selected = self.summary.loc[self.summary.group == group]
            self.assertEqual(selected.run_name.tolist(), ["Baseline", *runs])
            self.assertTrue(selected.label.is_unique)

    def test_loss_lengths_zero_epochs_and_convergence(self):
        for row in self.summary.itertuples():
            history = self.history.loc[
                (self.history.group == row.group) & (self.history.run_id == row.run_id)
            ]
            self.assertEqual(history.epoch.tolist(), list(range(row.completed_epochs + 1)))
            self.assertEqual(history.iloc[0].training_loss, row.initial_training_loss)
            self.assertEqual(history.iloc[-1].training_loss, row.final_training_loss)
        stopped = self.summary.loc[(self.summary.group == "Stopping") & ~self.summary.is_baseline]
        self.assertEqual(stopped.completed_epochs.tolist(), [0, 1])

    def test_metrics_from_confusion_counts(self):
        for row in self.summary.itertuples():
            probabilities = np.array([
                predict(np.array(row.final_w), x, row.final_b) for x in self.x_test.to_numpy()
            ])
            predictions = probabilities >= 0.5
            tp = np.sum(predictions & (self.y_test == 1))
            fp = np.sum(predictions & (self.y_test == 0))
            fn = np.sum(~predictions & (self.y_test == 1))
            self.assertAlmostEqual(row.precision, tp / (tp + fp) if tp + fp else 0)
            self.assertAlmostEqual(row.recall, tp / (tp + fn) if tp + fn else 0)
            self.assertAlmostEqual(row.f1, 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
            self.assertAlmostEqual(row.accuracy, np.mean(predictions == self.y_test))

    def test_group_artifacts_round_trip_and_readable_plots(self):
        self.assertEqual({p.name for p in self.run_dir.iterdir()}, {"group_001", "group_002"})
        for number, group in enumerate(self.groups, 1):
            directory = self.run_dir / f"group_{number:03d}"
            self.assertEqual({p.name for p in directory.iterdir()}, {
                "cost.png", "metrics.png", "summary.csv", "loss_history.csv",
            })
            saved = pd.read_csv(directory / "summary.csv")
            for column in ("initial_w", "final_w"):
                saved[column] = saved[column].map(json.loads)
            expected = self.summary.loc[self.summary.group == group].reset_index(drop=True)
            pd.testing.assert_frame_equal(saved, expected, check_exact=False)
            history = self.history.loc[self.history.group == group].reset_index(drop=True)
            pd.testing.assert_frame_equal(pd.read_csv(directory / "loss_history.csv"), history)
            for filename in ("cost.png", "metrics.png"):
                image = plt.imread(directory / filename)
                self.assertGreater(image.shape[0], 400)
                self.assertGreater(image.std(), 0)
        self.assertEqual(plt.get_fignums(), [])

    def test_invalid_inputs_fail_before_training_or_artifacts(self):
        invalid = [
            {}, [], {"g": {}}, {"": {"r": {}}}, {"g": {"": {}}},
            {"g": {"r": []}}, {"g": {"r": {"alpha": 0.1}}},
            {"g": {"r": {"initial_w": [0., 1., 2.]}}},
            {"g": {"r": {"alfa": 0}}}, {"g": {"r": {"alfa": None}}},
            {"g": {"r": {"stop_condition": "unknown"}}},
            {"g": {"r": {"epoch_count": 1.5}}},
            {"g": {"r": {"tolerance": -1}}},
        ]
        with patch.object(run_test, "_prepare_data", return_value=self.data), patch.object(run_test, "run_reg_log") as trainer:
            for groups in invalid:
                with self.subTest(groups=groups), self.assertRaises(ValueError):
                    run_test.run_tests(groups, output_dir=self.root / "invalid")
            trainer.assert_not_called()
        self.assertFalse((self.root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
