from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lista2.reg_log import run_reg_log
from lista3.experiments.config import ExperimentConfig, build_test_groups
from lista3.experiments.data import prepare_data_variants
from lista3.experiments.run import run_tests
from lista3.experiments.training import build_model, evaluate, train_experiment


def synthetic_data():
    rng = np.random.default_rng(42)
    return (rng.normal(size=(4, 12)), rng.normal(size=(4, 6)),
            np.array([[0., 1.] * 6]), np.array([[0., 1.] * 3]))


class PreprocessingTests(unittest.TestCase):
    def test_shared_split_train_only_fit_and_identical_categorical_encoding(self):
        train = pd.DataFrame({
            **{name: np.arange(8, dtype=float) + offset
               for offset, name in enumerate(
                   ("age", "trestbps", "chol", "thalach", "oldpeak", "ca"))},
            **{name: [0, 1] * 4 for name in
               ("sex", "cp", "fbs", "restecg", "exang", "slope", "thal")},
        })
        train.loc[0, "age"] = np.nan
        test = train.iloc[:4].copy()
        test.index += 100
        test.loc[:, "age"] = [1000., 2000., 3000., 4000.]
        test.loc[:, "cp"] = 99  # Unknown test category must not add columns.
        y_train = pd.Series(["Healthy", "Disease"] * 4, index=train.index)
        y_test = pd.Series(["Healthy", "Disease"] * 2, index=test.index)
        with patch("lista3.experiments.data.split_data", return_value=(
            train, test, y_train, y_test,
        )) as split:
            variants = prepare_data_variants()
        split.assert_called_once_with()
        normalized, raw = variants[True], variants[False]
        self.assertEqual(normalized[0].shape, raw[0].shape)
        np.testing.assert_allclose(normalized[0][:6].mean(axis=1), 0, atol=1e-14)
        # Raw imputation uses the training median, not the extreme test ages.
        self.assertEqual(raw[0][0, 0], train["age"].median())
        np.testing.assert_array_equal(raw[1][0], test["age"])
        imputed = train["age"].fillna(train["age"].median()).to_numpy()
        np.testing.assert_allclose(normalized[1][0],
                                   (test["age"] - imputed.mean()) / imputed.std())
        for index in (0, 1):
            np.testing.assert_array_equal(normalized[index][6:], raw[index][6:])
        for index in (2, 3):
            np.testing.assert_array_equal(normalized[index], raw[index])
        np.testing.assert_array_equal(raw[2], [[0., 1.] * 4])


class TrainingTests(unittest.TestCase):
    def test_linear_mlp_matches_lista2_logistic_regression(self):
        data = synthetic_data()
        mlp = train_experiment(ExperimentConfig(), data, epoch_count=23, seed=0)
        logistic = train_experiment(ExperimentConfig(model_type="logistic"), data,
                                    epoch_count=23, seed=0)
        pd.testing.assert_frame_equal(mlp[1], logistic[1], atol=1e-13, rtol=1e-12)
        pd.testing.assert_frame_equal(mlp[2], logistic[2], atol=1e-13, rtol=1e-12)
        self.assertEqual(mlp[1]["epoch"].tolist(), [0, 10, 20, 23])
        self.assertEqual(mlp[2]["epoch"].tolist(), list(range(24)))

    def test_evaluation_frequency_does_not_change_training(self):
        config = ExperimentConfig(hidden_widths=(4, 4))
        every_epoch = train_experiment(config, synthetic_data(), epoch_count=13,
                                       seed=0, metric_interval=1)
        sparse = train_experiment(config, synthetic_data(), epoch_count=13,
                                  seed=0, metric_interval=10)
        pd.testing.assert_frame_equal(every_epoch[2], sparse[2])
        for metric in ("f1", "recall", "precision", "evaluation_loss"):
            self.assertEqual(every_epoch[0][metric], sparse[0][metric])

    def test_metrics_and_no_positive_predictions(self):
        scores = evaluate(np.array([[0.9, 0.8, 0.1, 0.2]]), np.array([[1, 0, 1, 0]]))
        for metric in ("f1", "precision", "recall", "accuracy"):
            self.assertEqual(scores[metric], 0.5)
        zero = evaluate(np.zeros((1, 4)), np.array([[1, 0, 1, 0]]))
        for metric in ("f1", "precision", "recall"):
            self.assertEqual(zero[metric], 0)


class SuiteTests(unittest.TestCase):
    def test_groups_deduplication_reports_and_checkpoints(self):
        groups = build_test_groups(4)
        self.assertEqual(list(groups), ["depth"])
        self.assertEqual([len(config.hidden_widths) for config in groups["depth"]],
                         [1, 2, 3, 4, 5, 10])
        self.assertEqual(len(set(config for group in groups.values() for config in group)), 6)
        data = synthetic_data()
        figures_before = plt.get_fignums()
        with TemporaryDirectory() as output_dir, patch(
            "lista3.experiments.run.prepare_data_variants", return_value={True: data, False: data},
        ) as prepare, patch(
            "lista3.experiments.run.train_experiment", wraps=train_experiment,
        ) as train, patch(
            "lista3.experiments.training.run_reg_log", wraps=run_reg_log,
        ) as logistic, redirect_stdout(StringIO()):
            summary, history, directory = run_tests(epoch_count=23, output_dir=output_dir)
            prepare.assert_called_once_with()
            self.assertEqual(train.call_count, 6)
            self.assertEqual(logistic.call_count, 0)
            self.assertEqual(len(summary), 6)
            self.assertTrue((summary["status"] == "completed").all())
            self.assertTrue((summary["completed_epochs"] == 23).all())
            self.assertTrue((summary["seed"] == 0).all())
            self.assertEqual(len(history), 6 * 4)
            losses = pd.read_csv(directory / "loss_history.csv")
            self.assertEqual(len(losses), 6 * 24)
            self.assertEqual(len(list(directory.rglob("*.png"))), 8 + 6)
            for name, configs in groups.items():
                group = pd.read_csv(directory / "groups" / name / "summary.csv")
                self.assertEqual(len(group), len(configs))
                self.assertEqual(group["run_name"].tolist(), [config.label for config in configs])
                pd.testing.assert_frame_equal(
                    pd.read_csv(directory / "groups" / name / "history.csv"),
                    history.loc[history["run_id"].isin(group["run_id"])].reset_index(drop=True),
                )
                plot_dir = directory / "groups" / name / "plots"
                self.assertEqual(len(list(plot_dir.glob("*.png"))), 8)
                image = plt.imread(plot_dir / "dashboard.png")
                self.assertGreater(image.shape[0], 100)
            memberships = pd.read_csv(directory / "groups.csv")
            self.assertEqual(len(memberships), sum(map(len, groups.values())))
        self.assertEqual(plt.get_fignums(), figures_before)

    def test_failed_run_preserves_partial_history_and_does_not_stop_suite(self):
        data = synthetic_data()
        failed_config = ExperimentConfig(hidden_widths=(4,))
        model = build_model(4, (4,), seed=0)
        original_step = model.step
        steps = 0

        def fail_on_second_step(learning_rate, *, optimizer=None):
            nonlocal steps
            original_step(learning_rate, optimizer=optimizer)
            steps += 1
            if steps == 2:
                model.layers[0].weights[0, 0] = np.inf

        model.step = fail_on_second_step
        with TemporaryDirectory() as output_dir, patch(
            "lista3.experiments.run.prepare_data_variants", return_value={True: data, False: data},
        ), patch("lista3.experiments.training.build_model", return_value=model), redirect_stdout(StringIO()):
            summary, history, directory = run_tests(
                {"failure": (failed_config, ExperimentConfig(model_type="logistic"))},
                epoch_count=3, output_dir=output_dir,
            )
            self.assertEqual(summary["status"].tolist(), ["failed", "completed"])
            self.assertEqual(summary.iloc[0]["failed_epoch"], 2)
            self.assertEqual(summary.iloc[0]["completed_epochs"], 1)
            self.assertTrue(summary.iloc[0][["f1", "precision", "recall"]].isna().all())
            losses = pd.read_csv(directory / "loss_history.csv")
            self.assertEqual(losses.loc[losses["run_id"] == "run_000", "epoch"].tolist(), [0, 1])
            self.assertEqual(history.loc[history["run_id"] == "run_000", "epoch"].tolist(), [0])
            self.assertTrue((directory / "groups/failure/plots/final_f1.png").exists())


if __name__ == "__main__":
    unittest.main()
