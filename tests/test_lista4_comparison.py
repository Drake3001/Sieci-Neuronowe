from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset

from lista2.utils import DataFrameManager
from lista4.comparison import comparison as comparison
from lista4.comparison import load_data
from lista4.shared import NeuralNetwork


class ComparisonTests(unittest.TestCase):
    def test_all_declared_models_support_binary_loss_and_repeatable_initialization(self):
        groups = comparison.declare_groups(25)
        by_name = {group.name: group for group in groups}
        self.assertEqual(len(by_name), 12)
        self.assertEqual([c.hidden_width for c in by_name['width'].runs], [6, 25, 100])
        self.assertEqual([c.hidden_layer_count for c in by_name['depth'].runs],
                         [1, 2, 3, 4, 5, 10])
        self.assertTrue(all(c.epoch_count == 30_000 for c in by_name['depth_30000'].runs))
        for group in groups:
            self.assertEqual(len({c.name for c in group.runs}), len(group.runs))
            for config in group.runs:
                with self.subTest(group=group.name, config=config.name):
                    model = config.build_net()
                    self.assertIsInstance(model, NeuralNetwork)
                    output = model(torch.zeros(3, 25))
                    self.assertEqual(output.shape, (3, 1))
                    self.assertTrue(torch.isfinite(config.loss(output, torch.zeros(3, 1))))
                    second = config.build_net()
                    for first_param, second_param in zip(model.parameters(), second.parameters()):
                        self.assertTrue(torch.equal(first_param, second_param))

    def test_variants_share_split_and_only_standardize_numerical_columns(self):
        categories = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
        numerical = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
        frame = pd.DataFrame({name: [0, 1, 0, 1] for name in categories})
        for name in numerical:
            frame[name] = [10., 20., 30., 40.]
        labels = pd.Series(['Healthy', 'Disease', 'Healthy', 'Disease'])
        split = (frame, frame.iloc[:2], labels, labels.iloc[:2])
        with patch.object(load_data, 'split_data', return_value=split) as split_mock:
            variants = load_data.transform_data_variants()
        split_mock.assert_called_once()
        normalized, raw = variants[True][0], variants[False][0]
        self.assertTrue(torch.equal(normalized.tensors[1], raw.tensors[1]))
        self.assertEqual(normalized.tensors[1].shape, (4, 1))
        self.assertEqual(normalized.tensors[1].dtype, torch.float32)
        self.assertFalse(torch.equal(normalized.tensors[0][:, :6], raw.tensors[0][:, :6]))
        self.assertTrue(torch.equal(normalized.tensors[0][:, 6:], raw.tensors[0][:, 6:]))
        first, _ = load_data.get_data_loaders(raw, raw, 2, seed=7)
        second, _ = load_data.get_data_loaders(raw, raw, 2, seed=7)
        self.assertTrue(torch.equal(torch.cat([x for x, _ in first]),
                                    torch.cat([x for x, _ in second])))

    def test_all_groups_complete_short_training_and_save_separate_histories(self):
        generator = torch.Generator().manual_seed(42)
        data = TensorDataset(torch.randn(8, 4, generator=generator),
                             torch.tensor([[0.], [1.]] * 4))
        original_groups = comparison.declare_groups(4)
        groups = [comparison.Group(group.name, [
            replace(config, epoch_count=3, metric_interval=2, log_interval=None)
            for config in group.runs
        ]) for group in original_groups]
        with TemporaryDirectory() as tmp:
            manager = DataFrameManager(run_dir=tmp)
            with patch.object(comparison, 'transform_data_variants',
                              return_value={True: (data, data), False: (data, data)}), \
                 patch.object(comparison, 'declare_groups', return_value=groups), \
                 patch.object(comparison, 'DataFrameManager', return_value=manager), \
                 redirect_stdout(StringIO()):
                comparison.main()
            for group in groups:
                for config in group.runs:
                    history = pd.read_csv(Path(tmp) / group.name / f'{config.name}.csv')
                    self.assertEqual(history.epoch.tolist(), [0, 2, 3])
                    self.assertTrue(history[['train_loss', 'test_loss', 'f1']].notna().all().all())
                    self.assertTrue(history.mean_batch_loss.iloc[1:].notna().all())


if __name__ == '__main__':
    unittest.main()
