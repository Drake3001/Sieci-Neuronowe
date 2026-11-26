from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset

from lista5.architecture.config import GROUPS, VARIANTS, Group, TrainingConfig, Variant
from lista5.architecture.report import generate_report
from lista5.architecture.run import run_architecture
from lista5.architecture.test_checkpoint import evaluate_checkpoint
from lista5.data import training_loaders, training_split
from lista5.training import build_model


def fake_data():
    generator = torch.Generator().manual_seed(7)
    data = TensorDataset(torch.rand(100, 3, 32, 32, generator=generator),
                         torch.arange(100) % 10)
    data.targets = data.tensors[1].tolist()
    data.classes = [f'class_{i}' for i in range(10)]
    return data


class ObserveMode(nn.Identity):
    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def forward(self, images):
        self.calls.append((self.training, torch.is_grad_enabled(), len(images)))
        return images


class ArchitectureTests(unittest.TestCase):
    def test_declared_models_have_expected_output_and_parameter_counts(self):
        counts = {
            'cnn_baseline': 69_610,
            'channels_16': 27_898,
            'channels_48': 125_146,
            'depth_1': 42_762,
            'depth_2': 60_362,
            'depth_4': 78_858,
            'depth_5': 88_106,
            'kernel_1': 44_266,
            'kernel_5': 120_298,
        }
        self.assertCountEqual(
            [variant_id for group in GROUPS for variant_id in group.variants],
            counts.keys() - {'depth_2', 'depth_4'},
        )
        for variant in VARIANTS:
            with self.subTest(variant=variant.id):
                model = build_model(variant.build, 0, torch.device('cpu'))
                self.assertEqual(sum(p.numel() for p in model.parameters()), counts[variant.id])
                for module in model.modules():
                    if isinstance(module, (nn.Conv2d, nn.Linear)):
                        self.assertEqual(torch.count_nonzero(module.bias).item(), 0)

    def test_matching_roles_keep_identical_weights_across_variants(self):
        device = torch.device('cpu')
        models = {variant.id: build_model(variant.build, 0, device) for variant in VARIANTS}
        baseline = dict(models['cnn_baseline'].named_parameters())
        for variant_id, model in models.items():
            for name, param in model.named_parameters():
                if name in baseline and param.shape == baseline[name].shape:
                    with self.subTest(variant=variant_id, layer=name):
                        self.assertTrue(torch.equal(param, baseline[name]))
        another_seed = build_model(VARIANTS[0].build, 1, device)
        self.assertFalse(torch.equal(another_seed.stem.weight, baseline['stem.weight']))

    def test_split_and_batch_order_are_shared(self):
        with patch('lista5.data.load_cifar', return_value=fake_data()):
            train, validation, _ = training_split('data', 0)
            again, _, _ = training_split('data', 0)
        self.assertEqual(train.indices, again.indices)
        self.assertFalse(set(train.indices) & set(validation.indices))
        self.assertEqual(sorted(validation.dataset.tensors[1][validation.indices].tolist()),
                         list(range(10)))
        first, *_ = training_loaders(train, validation, 32, 7)
        torch.rand(100)
        second, *_ = training_loaders(train, validation, 32, 7)
        for _ in range(2):
            for (first_images, _), (second_images, _) in zip(first, second, strict=True):
                torch.testing.assert_close(first_images, second_images)

    def test_training_report_and_checkpoint_evaluation(self):
        calls = []

        def build():
            return nn.Sequential(ObserveMode(calls), nn.Conv2d(3, 4, 3), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Flatten(), nn.LazyLinear(10))

        data = fake_data()
        variants = (Variant('broken', 'Broken', lambda: nn.Sequential(nn.Flatten())),
                    Variant('cnn', 'CNN', build))
        groups = (Group('a', 'Kanały', ('broken', 'cnn')), Group('b', 'Filtry', ('cnn',)))
        config = TrainingConfig(epochs=1, batch_size=32, device='cpu')

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            baseline = Path(tmp) / 'baseline'
            baseline.mkdir()
            history = pd.DataFrame({
                'epoch': [0, 1], 'train_loss': [2.4, 2.0], 'train_accuracy': [.1, .4],
                'validation_loss': [2.5, 2.1], 'validation_accuracy': [.1, .3],
                'train_f1_score_avg': [.1, .4], 'validation_f1_score_avg': [.1, .3],
            })
            history.to_csv(baseline / 'history.csv', index=False)
            torch.save({'epoch': 1, 'classes': data.classes,
                        'config': {'epochs': 1, 'seed': 0, 'device': 'cuda'}},
                       baseline / 'best_model.pt')

            with patch('lista5.data.load_cifar', return_value=data) as load:
                output = run_architecture(variants, groups, config, output_dir=tmp,
                                          baseline_dir=baseline)
                self.assertEqual(load.call_count, 1)
                self.assertTrue(load.call_args.kwargs['train'])

            summary = pd.read_csv(output / 'summary.csv').set_index('variant_id')
            self.assertEqual(summary.status.to_dict(), {'broken': 'failed', 'cnn': 'completed'})
            self.assertGreater(summary.loc['cnn', 'parameter_count'], 0)
            metadata = json.loads((output / 'config.json').read_text())
            self.assertIn('device', metadata['baseline']['differences'])
            self.assertTrue((output / 'baseline_summary.csv').is_file())
            with np.load(output / 'split_indices.npz') as indices:
                self.assertEqual(len(indices['train']), 90)

            run = output / 'runs/cnn/0'
            checkpoint = run / 'best_model.pt'
            history = pd.read_csv(run / 'history.csv')
            best = torch.load(checkpoint, weights_only=True)
            last = torch.load(run / 'last_model.pt', weights_only=True)
            self.assertEqual(best['epoch'], history.validation_loss.idxmin())
            self.assertEqual(last['epoch'], 1)
            self.assertEqual([size for training, grads, size in calls if training], [32, 32, 26])
            self.assertTrue(all(training == grads for training, grads, _ in calls))

            for group in ('a', 'b'):
                self.assertTrue((output / f'groups/{group}/plots/loss.pdf').is_file())
            figure = output / 'groups/b/plots/loss.png'
            figure.unlink()
            with patch('lista5.training.train_one_epoch') as train:
                generate_report(output)
                train.assert_not_called()
            self.assertTrue(figure.is_file())

            with patch('lista5.architecture.test_checkpoint.load_cifar', return_value=data) as load:
                results = evaluate_checkpoint(checkpoint, variants, device='cpu')
                self.assertFalse(load.call_args.kwargs['train'])
            metrics = pd.read_csv(results / 'metrics.csv').iloc[0]
            matrix = pd.read_csv(results / 'confusion_matrix.csv', index_col=0).to_numpy()
            self.assertEqual(matrix.sum(), len(data))
            self.assertAlmostEqual(np.trace(matrix) / len(data), metrics.accuracy)

