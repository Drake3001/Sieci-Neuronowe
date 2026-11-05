from contextlib import redirect_stdout
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lista3.experiments.config import ExperimentConfig, InitializationConfig, build_test_groups
from lista3.experiments.run import _create_manager, run_tests
from lista3.experiments.test_cases import TEST_CASES
from lista3.experiments.test_cases.test_case2 import build_test_groups as build_case2
from lista3.experiments.training import build_model, initialization_stds, train_experiment
from lista3.cli import main


def synthetic_data():
    rng = np.random.default_rng(42)
    return (rng.normal(size=(4, 35)), rng.normal(size=(4, 8)),
            np.array([[0., 1.] * 17 + [0.]]), np.array([[0., 1.] * 4]))


class Case2ConfigurationTests(unittest.TestCase):
    def test_seven_runs_and_one_factor_per_group(self):
        groups = build_case2(4)
        self.assertEqual(list(groups), ["batching", "initialization", "optimizer"])
        self.assertEqual([len(group) for group in groups.values()], [3, 4, 2])
        self.assertEqual(len(set(config for group in groups.values() for config in group)), 7)
        baseline = groups["batching"][0]
        self.assertEqual(baseline.hidden_widths, (4,))
        self.assertEqual(baseline.initialization, InitializationConfig(output_std=0.01))
        self.assertEqual(baseline.optimizer.method, "gd")
        self.assertEqual(baseline.optimizer.learning_rate, 0.01)
        self.assertIsNone(baseline.batch_size)
        for group in groups.values():
            self.assertIs(group[0], baseline)
        for group_id, field in (("batching", "batch_size"),
                                ("initialization", "initialization"),
                                ("optimizer", "optimizer")):
            for config in groups[group_id]:
                self.assertEqual(replace(config, **{field: getattr(baseline, field)}), baseline)

    def test_depth_and_initializer_output_override(self):
        configs = set(config for group in build_case2(4, hidden_layer_count=3).values()
                      for config in group)
        output_weights = []
        for config in configs:
            self.assertEqual(config.hidden_widths, (4, 4, 4))
            self.assertEqual(config.initialization.output_std, 0.01)
            stds = initialization_stds(4, config.hidden_widths, config.initialization)
            expected = (np.sqrt(2 / 4) if config.initialization.method == "he"
                        else config.initialization.std)
            np.testing.assert_allclose(stds, [expected, expected, expected, 0.01])
            model = build_model(4, config.hidden_widths, initialization=config.initialization)
            output_weights.append(model.layers[-1].weights)
            self.assertTrue(all(np.count_nonzero(layer.biases) == 0 for layer in model.layers))
        for weights in output_weights[1:]:
            np.testing.assert_array_equal(weights, output_weights[0])
        self.assertEqual(initialization_stds(4, (4,), InitializationConfig(std=2)), [2, 2])
        for value in (0, -1, True, 1.5):
            with self.subTest(hidden_layer_count=value), self.assertRaises(ValueError):
                build_case2(4, hidden_layer_count=value)
        for value in (0, -1, True, float("inf"), float("nan")):
            with self.subTest(output_std=value), self.assertRaises(ValueError):
                InitializationConfig(output_std=value)

    def test_original_baseline_training_is_identical(self):
        first = build_test_groups(4)["depth"][0]
        second = build_case2(4)["batching"][0]
        first_model = build_model(4, first.hidden_widths, initialization=first.initialization)
        second_model = build_model(4, second.hidden_widths, initialization=second.initialization)
        for a, b in zip(first_model.layers, second_model.layers):
            np.testing.assert_array_equal(a.weights, b.weights)
        a = train_experiment(first, synthetic_data(), epoch_count=13, seed=0)
        b = train_experiment(second, synthetic_data(), epoch_count=13, seed=0)
        pd.testing.assert_frame_equal(a[1], b[1])
        pd.testing.assert_frame_equal(a[2], b[2])


class CaseSelectionTests(unittest.TestCase):
    def test_cli_defaults_and_case_selection(self):
        for arguments, expected in (([], "test_case1"),
                                    (["--test-case", "test_case2"], "test_case2")):
            with self.subTest(case=expected), patch("sys.argv", ["lista3", "tests", *arguments]), patch(
                "lista3.run_test.run_tests",
            ) as run:
                main()
                self.assertEqual(run.call_args.kwargs["test_case"], expected)
                self.assertEqual(run.call_args.kwargs["epoch_count"], 10000)
        with patch("sys.argv", ["lista3", "tests", "--test-case", "test_case2", "--epochs", "3"]), patch(
            "lista3.run_test.run_tests",
        ) as run:
            main()
            self.assertEqual(run.call_args.kwargs["epoch_count"], 3)

    def test_invalid_selection_rejected_before_fetching_data(self):
        with patch("lista3.experiments.run.prepare_data_variants") as prepare:
            with self.assertRaises(ValueError):
                run_tests(test_case="unknown")
            with self.assertRaises(ValueError):
                run_tests({"custom": (ExperimentConfig(),)}, test_case="test_case2")
            prepare.assert_not_called()

    def test_default_directories_and_override(self):
        with TemporaryDirectory() as temporary, patch(
            "lista3.experiments.run.__file__",
            str(Path(temporary) / "src/lista3/experiments/run.py"),
        ):
            first = _create_manager(None)
            second = _create_manager(None, test_case="test_case2")
            expected = Path(temporary) / "src/lista3/results"
            self.assertEqual(first.run_dir.parent, expected)
            self.assertEqual(second.run_dir.parent, expected / "test_case2")
            override = _create_manager(Path(temporary) / "override", test_case="test_case2")
            self.assertEqual(override.run_dir.parent, Path(temporary) / "override")


class Case2ReportTests(unittest.TestCase):
    def test_short_run_reports_all_seven_configs_and_both_axes(self):
        data = synthetic_data()
        figures_before = plt.get_fignums()
        # This is the same declaration parameter used by the default registry.
        declaration = partial(build_case2, hidden_layer_count=2)
        with TemporaryDirectory() as output_dir, patch.dict(TEST_CASES, {"test_case2": declaration}), patch(
            "lista3.experiments.run.prepare_data_variants", return_value={True: data, False: data},
        ), patch(
            "lista3.experiments.run.train_experiment", wraps=train_experiment,
        ) as train, redirect_stdout(StringIO()):
            summary, history, directory = run_tests(test_case="test_case2", epoch_count=3,
                                                    metric_interval=2, output_dir=output_dir)
            self.assertEqual(train.call_count, 7)
            self.assertEqual(len(summary), 7)
            self.assertTrue((summary.status == "completed").all())
            self.assertTrue((summary.test_case == "test_case2").all())
            self.assertTrue((summary.configured_hidden_layer_count == 2).all())
            self.assertTrue((summary.output_initialization_std == 0.01).all())
            losses = pd.read_csv(directory / "loss_history.csv")
            memberships = pd.read_csv(directory / "groups.csv")
            self.assertEqual(len(memberships), 9)
            self.assertEqual(len(list(directory.rglob("*.png"))), 46)
            for row in summary.itertuples():
                updates = 35 if row.requested_batch_size == 1 else 2 if row.requested_batch_size == 32 else 1
                self.assertEqual(row.updates_completed, 3 * updates)
                selected = history.loc[history.run_id == row.run_id]
                self.assertEqual(selected.epoch.tolist(), [0, 2, 3])
                self.assertEqual(selected.updates_completed.tolist(), [0, 2 * updates, 3 * updates])
                selected_loss = losses.loc[losses.run_id == row.run_id]
                self.assertEqual(selected_loss.updates_completed.tolist(), [0, updates, 2 * updates, 3 * updates])
                pd.testing.assert_frame_equal(pd.read_csv(directory / "runs" / row.run_id / "history.csv"),
                                              selected.reset_index(drop=True))
                self.assertTrue((directory / "runs" / row.run_id / "dashboard.png").exists())
            for group_id in ("batching", "initialization", "optimizer"):
                plot_dir = directory / "groups" / group_id / "plots"
                self.assertEqual(len(list(plot_dir.glob("*.png"))), 13)
                self.assertTrue((plot_dir / "dashboard_updates.png").exists())
                self.assertGreater(plt.imread(plot_dir / "dashboard_updates.png").shape[0], 100)
                group = pd.read_csv(directory / "groups" / group_id / "summary.csv")
                self.assertEqual(group.iloc[0].run_id, "run_000")
        self.assertEqual(plt.get_fignums(), figures_before)

    def test_failed_initializer_retains_history_and_continues(self):
        data = synthetic_data()
        groups = build_case2(4)
        baseline = groups["batching"][0]
        broken = groups["initialization"][-1]
        model = build_model(4, (4,))
        original_step = model.step
        calls = 0

        def fail_second_step(learning_rate, *, optimizer=None):
            nonlocal calls
            original_step(learning_rate, optimizer=optimizer)
            calls += 1
            if calls == 2:
                model.layers[0].weights[0, 0] = np.inf

        model.step = fail_second_step

        def build(feature_count, hidden_widths, seed, *, initialization):
            if initialization.std == 10:
                return model
            return build_model(feature_count, hidden_widths, seed, initialization=initialization)

        with TemporaryDirectory() as output_dir, patch.dict(
            TEST_CASES, {"test_case2": lambda d: {"initialization": (broken, baseline)}},
        ), patch(
            "lista3.experiments.run.prepare_data_variants", return_value={True: data, False: data},
        ), patch("lista3.experiments.training.build_model", side_effect=build), redirect_stdout(StringIO()):
            summary, history, directory = run_tests(test_case="test_case2", epoch_count=3,
                                                    output_dir=output_dir)
            self.assertEqual(summary.status.tolist(), ["failed", "completed"])
            self.assertEqual(summary.iloc[0].completed_epochs, 1)
            self.assertTrue(summary.iloc[0][["f1", "recall", "precision"]].isna().all())
            self.assertEqual(history.loc[history.run_id == "run_000", "updates_completed"].tolist(), [0])
            self.assertTrue((directory / "groups/initialization/plots/dashboard_updates.png").exists())


if __name__ == "__main__":
    unittest.main()
