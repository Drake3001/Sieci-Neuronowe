from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lista4.baseline import run_baseline
from lista4.shared import evaluate, train_one_epoch


def fake_data():
    generator = torch.Generator().manual_seed(7)
    train = TensorDataset(torch.rand(100, 3, 32, 32, generator=generator), torch.arange(100) % 10)
    train.targets = train.tensors[1].tolist()
    train.classes = [f'class_{i}' for i in range(10)]
    test = TensorDataset(torch.rand(20, 3, 32, 32, generator=generator), torch.arange(20) % 10)
    return train, test


class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def test_multiclass_and_existing_binary_metrics(self):
        model = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(3))
        data = TensorDataset(torch.tensor([[4., 0., 0.], [0., 4., 0.], [0., 4., 0.]]),
                             torch.tensor([0, 1, 2]))
        result = evaluate(model, DataLoader(data, batch_size=2), nn.CrossEntropyLoss(), task='multiclass')
        self.assertAlmostEqual(result.accuracy, 2 / 3)
        self.assertAlmostEqual(result.f1, 5 / 9)
        self.assertAlmostEqual(result.loss, nn.CrossEntropyLoss()(data.tensors[0], data.tensors[1]).item(), places=6)
        binary = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            binary.weight.fill_(1.)
        loader = DataLoader(TensorDataset(torch.tensor([[-2.], [2.]]), torch.tensor([[0.], [1.]])))
        self.assertEqual(evaluate(binary, loader, nn.BCEWithLogitsLoss()).f1, 1.)
        with self.assertRaises(ValueError):
            evaluate(binary, loader, nn.BCEWithLogitsLoss(), task='unknown')

    def test_split_is_disjoint_stratified_and_reproducible(self):
        dataset, _ = fake_data()
        train, validation = run_baseline.split_training_data(dataset, 0)
        again, _ = run_baseline.split_training_data(dataset, 0)
        self.assertEqual(train.indices, again.indices)
        self.assertEqual(len(train), 90)
        self.assertEqual(len(validation), 10)
        self.assertFalse(set(train.indices) & set(validation.indices))
        self.assertEqual(set(train.indices) | set(validation.indices), set(range(100)))
        self.assertEqual(sorted(np.asarray(dataset.targets)[validation.indices]), list(range(10)))

    def test_fetch_data_uses_same_normalization_for_train_and_test(self):
        with patch.object(run_baseline.datasets, 'CIFAR10') as cifar:
            run_baseline.fetch_data('/tmp/cifar-test')
        calls = cifar.call_args_list
        self.assertTrue(calls[0].kwargs['train'])
        self.assertFalse(calls[1].kwargs['train'])
        transform = calls[0].kwargs['transform']
        self.assertIs(transform, calls[1].kwargs['transform'])
        for value, expected in [(0, -1.), (255, 1.)]:
            image = transform(torch.full((3, 32, 32), value, dtype=torch.uint8))
            self.assertEqual(image.dtype, torch.float32)
            torch.testing.assert_close(image, torch.full_like(image, expected))

    def test_model_shape_loss_and_update(self):
        model = run_baseline.build_model()
        data, _ = fake_data()
        loader = DataLoader(data, batch_size=32)
        self.assertEqual(model(data.tensors[0][:2]).shape, (2, 10))
        before = model.net[0].weight.detach().clone()
        loss = train_one_epoch(loader, model, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters()))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.net[0].weight))

    def test_pipeline_outputs_and_checkpoint_reload(self):
        data = fake_data()
        with TemporaryDirectory() as tmp, patch.object(run_baseline, 'fetch_data', return_value=data), \
                redirect_stdout(StringIO()):
            output = run_baseline.main(epochs=2, batch_size=32, device='cpu', output_dir=tmp)
            self.assertEqual(len(pd.read_csv(output / 'history.csv')), 3)
            checkpoint = torch.load(output / 'best_model.pt', weights_only=True)
            history = pd.read_csv(output / 'history.csv')
            self.assertTrue(history[['train_f1_score_avg', 'validation_f1_score_avg']]
                            .apply(lambda column: column.between(0, 1).all()).all())
            self.assertEqual(checkpoint['epoch'], int(history.validation_loss.idxmin()))
            model = run_baseline.build_model()
            model.load_state_dict(checkpoint['state_dict'])
            metrics = evaluate(model, DataLoader(data[1], batch_size=32), nn.CrossEntropyLoss(), task='multiclass')
            saved = pd.read_csv(output / 'metrics.csv').iloc[0]
            self.assertAlmostEqual(saved.loss, metrics.loss)
            self.assertAlmostEqual(saved.accuracy, metrics.accuracy)
            matrix = pd.read_csv(output / 'confusion_matrix.csv', index_col=0)
            self.assertEqual(matrix.to_numpy().sum(), 20)
            self.assertAlmostEqual(np.trace(matrix) / 20, metrics.accuracy)
            for name in ['loss', 'accuracy', 'f1_score_avg', 'confusion_matrix']:
                for extension in ['png', 'pdf']:
                    self.assertGreater((output / f'{name}.{extension}').stat().st_size, 100)

    def test_invalid_settings_fail_before_loading_data(self):
        with patch.object(run_baseline, 'fetch_data') as fetch:
            for options in [{'epochs': 0}, {'batch_size': 0}, {'seed': -1},
                            {'learning_rate': float('nan')}]:
                with self.assertRaises(ValueError):
                    run_baseline.main(**options)
            fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
