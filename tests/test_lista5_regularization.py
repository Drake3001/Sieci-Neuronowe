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

from lista4.shared import train_one_epoch
from lista5.architecture.config import TrainingConfig
from lista5.regularization.config import Regularization, TRIALS, Trial, select_trials, validate_roles
from lista5.regularization.extend import extend_dropout
from lista5.regularization.report import generate_report
from lista5.regularization.run import run_regularization
from lista5.training import build_model
from test_lista5_architecture import fake_data


class RegularizationTests(unittest.TestCase):
    def test_dropout_extension_loads_last_weights_and_numbers_only_new_epochs(self):
        data = fake_data()
        config = TrainingConfig(epochs=1, batch_size=32, device='cpu')
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch('lista5.data.load_cifar', return_value=data),
              patch('lista5.regularization.extend.plot_history') as plot):
            source = run_regularization('dropout', 'cnn_baseline', config, output_dir=tmp,
                                        trial_id='dropout_050')
            self.assertEqual(pd.read_csv(source / 'summary.csv').variant_id.tolist(), ['dropout_050'])
            folder = source / 'runs/dropout_050/0'
            original_history = (folder / 'history.csv').read_bytes()
            checkpoint_path = folder / 'last_model.pt'
            checkpoint = torch.load(checkpoint_path, weights_only=True)
            original_checkpoint = checkpoint_path.read_bytes()
            updates = []

            def observe(loader, model, criterion, optimizer):
                if not updates:
                    self.assertIsInstance(optimizer, torch.optim.AdamW)
                    self.assertFalse(optimizer.state)
                    self.assertEqual(optimizer.param_groups[0]['lr'], 0.001)
                    self.assertEqual(model.dropout.p, 0.50)
                    for key, expected in checkpoint['state_dict'].items():
                        torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)
                updates.append(True)
                return train_one_epoch(loader, model, criterion, optimizer)

            with patch('lista5.training.train_one_epoch', side_effect=observe):
                output = extend_dropout(checkpoint_path, additional_epochs=2, output_dir=tmp)
            self.assertEqual(len(updates), 2)
            self.assertNotEqual(output, source)
            self.assertEqual((folder / 'history.csv').read_bytes(), original_history)
            self.assertEqual(checkpoint_path.read_bytes(), original_checkpoint)
            self.assertEqual(pd.read_csv(output / 'history.csv').epoch.tolist(), [0, 1, 2, 3])
            best = torch.load(output / 'best_model.pt', weights_only=True)
            last = torch.load(output / 'last_model.pt', weights_only=True)
            self.assertIn(best['epoch'], (2, 3))
            self.assertEqual(last['epoch'], 3)
            self.assertTrue(last['extension']['optimizer_restarted'])
            plot.assert_called_once()
            self.assertEqual(plot.call_args.kwargs['restart_epoch'], 1)

            with self.assertRaisesRegex(ValueError, 'last_model.pt'):
                extend_dropout(folder / 'best_model.pt', output_dir=tmp)
            torch.save(dict(checkpoint, validation_loss=-1), checkpoint_path)
            with self.assertRaisesRegex(ValueError, 'Historia źródłowa'):
                extend_dropout(checkpoint_path, output_dir=tmp)

    def test_empty_group_rejected_before_loading_data(self):
        with (patch.dict(TRIALS, {'dropout': ()}),
              patch('lista5.regularization.run.training_split') as split):
            with self.assertRaisesRegex(ValueError, 'Brak wariantów grupy dropout'):
                run_regularization('dropout', 'cnn_baseline', TrainingConfig())
            split.assert_not_called()

    def test_experiment_matrix_for_cnn_baseline(self):
        expected = {
            'baseline': {'baseline': (0.0, 0.0, ())},
            'dropout': {
                'dropout_025': (0.25, 0.0, ()),
                'dropout_050': (0.50, 0.0, ()),
            },
            'weight_decay': {
                'decay_001': (0.0, 0.01, ()),
                'decay_010': (0.0, 0.10, ()),
            },
            'batch_norm': {
                'bn_final': (0.0, 0.0, ('final',)),
                'bn_all': (0.0, 0.0, ('stem', 'middle', 'final')),
            },
        }
        self.assertEqual(set(TRIALS), set(expected))
        for group, variants in expected.items():
            with self.subTest(group=group):
                base, trials = select_trials(group, 'cnn_baseline')
                model = base.build()
                actual = {}
                for trial in trials:
                    settings = trial.settings
                    validate_roles(model, settings)
                    actual[trial.id] = (
                        settings.dropout_p, settings.weight_decay, settings.batch_norm_roles,
                    )
                self.assertEqual(actual, variants)

    def test_model_modes_and_common_initial_weights(self):
        base, _ = select_trials('baseline', 'cnn_baseline')
        device = torch.device('cpu')
        control = build_model(base.build, 0, device)
        dropout_settings = Regularization(dropout_p=0.5)
        bn_settings = Regularization(batch_norm_roles=('middle',))
        dropout = build_model(lambda: dropout_settings.build_model(base.build), 0, device)
        normalized = build_model(lambda: bn_settings.build_model(base.build), 0, device)
        for model in (dropout, normalized):
            params = dict(model.named_parameters())
            for name, expected in control.named_parameters():
                self.assertTrue(torch.equal(params[name], expected))

        self.assertEqual(list(dropout._modules)[-2:], ['dropout', 'classifier'])
        probe = torch.ones(4, 128)
        self.assertTrue(torch.equal(dropout.dropout(probe), probe))
        dropout.train()
        self.assertFalse(torch.equal(dropout.dropout(probe), probe))

        self.assertEqual(list(normalized._modules)[3:6], ['middle', 'middle_bn', 'middle_relu'])
        batch_norm = normalized.middle_bn
        bn_probe = torch.ones(4, 32, 8, 8)
        batch_norm(bn_probe)
        self.assertEqual(batch_norm.num_batches_tracked.item(), 0)
        self.assertTrue(torch.equal(batch_norm.running_mean, torch.zeros(32)))
        normalized.train()
        batch_norm(bn_probe)
        self.assertEqual(batch_norm.num_batches_tracked.item(), 1)
        self.assertGreater(batch_norm.running_mean[0].item(), 0)

    def test_adamw_varies_only_weight_decay(self):
        model = nn.Linear(2, 2)
        plain = Regularization().build_optimizer(model.parameters(), lr=0.001)
        decay = Regularization(weight_decay=0.02).build_optimizer(model.parameters(), lr=0.001)
        self.assertIsInstance(plain, torch.optim.AdamW)
        self.assertIsInstance(decay, torch.optim.AdamW)
        self.assertEqual(plain.defaults['weight_decay'], 0)
        self.assertEqual(decay.defaults['weight_decay'], 0.02)
        self.assertEqual(plain.defaults | {'weight_decay': 0.02}, decay.defaults)

    def test_runner_saves_baseline_and_report_pairs_compatible_runs(self):
        data = fake_data()
        config = TrainingConfig(epochs=1, batch_size=32, device='cpu')
        trial = Trial('dropout_example', 'Dropout test fixture', Regularization(dropout_p=0.25))
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.dict(TRIALS, {'dropout': (trial,)}),
              patch('lista5.data.load_cifar', return_value=data) as load,
              patch('lista5.regularization.report.plot_history') as plot):
            root = Path(tmp)
            baseline = run_regularization('baseline', 'cnn_baseline', config, output_dir=root)
            dropout = run_regularization('dropout', 'cnn_baseline', config, output_dir=root)
            self.assertEqual(load.call_count, 2)
            self.assertTrue(all(call.kwargs['train'] for call in load.call_args_list))

            baseline_path = baseline / 'runs/baseline/0'
            dropout_path = dropout / 'runs/dropout_example/0'
            checkpoint = torch.load(dropout_path / 'last_model.pt', weights_only=True)
            self.assertEqual(checkpoint['optimizer'], 'AdamW')
            self.assertEqual(checkpoint['regularization']['dropout_p'], 0.25)
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertTrue((dropout_path / 'best_model.pt').is_file())

            output = generate_report(baseline, dropout_dir=dropout, output_dir=root)
            comparison = pd.read_csv(output / 'comparison.csv')
            row = comparison.iloc[0]
            self.assertEqual(row.variant_id, trial.id)
            self.assertEqual(len(comparison), 1)
            best_loss = lambda path: pd.read_csv(path / 'history.csv')['validation_loss'].min()
            self.assertAlmostEqual(row.delta_best_validation_loss,
                                   best_loss(dropout_path) - best_loss(baseline_path))
            plot.assert_called_once()

            summary = pd.read_csv(dropout / 'summary.csv')
            summary['status'] = 'failed'
            summary['error'] = 'synthetic failure'
            summary.to_csv(dropout / 'summary.csv', index=False)
            output = generate_report(baseline, dropout_dir=dropout, output_dir=root)
            self.assertTrue(pd.read_csv(output / 'comparison.csv').empty)
            coverage = pd.read_csv(output / 'coverage.csv').set_index('group')
            self.assertEqual(coverage.loc['dropout', 'status'], 'failed')

            config_path = dropout / 'config.json'
            metadata = json.loads(config_path.read_text())
            metadata['training']['batch_size'] += 1
            config_path.write_text(json.dumps(metadata))
            split_path = dropout / 'split_indices.npz'
            with np.load(split_path) as indices:
                train, validation = indices['train'], indices['validation']
            np.savez(split_path, train=train[::-1], validation=validation)
            with self.assertRaisesRegex(ValueError, r'training\.batch_size, split_indices'):
                generate_report(baseline, dropout_dir=dropout, output_dir=root)
