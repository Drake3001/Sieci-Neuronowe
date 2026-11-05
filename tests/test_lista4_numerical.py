from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from lista2.reg_log import sigmoid
from lista4.comparison import compare_bce, compare_gradients, compare_logits
from lista4.comparison.diagnostic_common import (
    DiagnosticConfig, backward_pair, build_pair, compare_arrays, forward_pair,
    linear_layers, load_data, parameter_arrays,
)


class NumericalComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = np.random.default_rng(42).normal(size=(3, 12))
        self.y = np.array([[0., 1.] * 6])

    def test_shared_float64_weights_biases_and_forward_have_correct_orientation(self):
        for widths in ((), (4,), (4, 4)):
            numpy_model, torch_model = build_pair(DiagnosticConfig('copy', widths=widths), 3)
            for source, target in zip(numpy_model.layers, linear_layers(torch_model)):
                np.testing.assert_array_equal(source.weights, target.weight.detach().numpy())
                np.testing.assert_array_equal(source.biases.reshape(-1), target.bias.detach().numpy())
                self.assertEqual(target.weight.dtype, torch.float64)
                self.assertEqual(target.weight.device.type, 'cpu')
            reference, candidate = forward_pair(numpy_model, torch_model, self.x)
            self.assertEqual(reference.shape, (1, 12))
            self.assertEqual(compare_arrays(reference, candidate)['status'], 'pass')

    def test_zero_and_extreme_bce_match_stable_reference(self):
        logits = np.array([-100., -10., 0., 10., 100.])
        for target in (0., 1.):
            legacy, stable, candidate, legacy_mean = compare_bce.loss_values(
                logits, np.full_like(logits, target))
            self.assertAlmostEqual(stable[2], np.log(2))
            self.assertEqual(compare_arrays(stable, candidate)['status'], 'pass')
            self.assertGreater(np.max(np.abs(legacy - candidate)), 60)
            self.assertAlmostEqual(legacy_mean, legacy.mean())

    def test_linear_gradients_match_analytic_mean_and_detect_double_averaging(self):
        numpy_model, torch_model = build_pair(DiagnosticConfig('linear', widths=()), 3)
        logits, _, _, _ = backward_pair(numpy_model, torch_model, self.x, self.y)
        delta = (sigmoid(logits) - self.y) / self.x.shape[1]
        np.testing.assert_allclose(numpy_model.layers[0].grad_weights, delta @ self.x.T)
        np.testing.assert_allclose(numpy_model.layers[0].grad_biases, delta.sum(axis=1, keepdims=True))
        for _, _, reference, candidate in parameter_arrays(numpy_model, torch_model, gradients=True):
            self.assertEqual(compare_arrays(reference, candidate)['status'], 'pass')
            self.assertEqual(compare_arrays(reference, candidate / self.x.shape[1])['status'], 'mismatch')

    def test_full_batch_gradient_equals_weighted_short_batch_gradients(self):
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(3, 242)), np.array([[0., 1.] * 121])
        numpy_model, torch_model = build_pair(DiagnosticConfig('batches', widths=(4, 4)), 3)
        backward_pair(numpy_model, torch_model, x, y)
        full = [(a.copy(), b.copy()) for _, _, a, b in parameter_arrays(
            numpy_model, torch_model, gradients=True)]
        sums = [(np.zeros_like(a), np.zeros_like(b)) for a, b in full]
        for start in range(0, 242, 32):
            backward_pair(numpy_model, torch_model, x[:, start:start + 32], y[:, start:start + 32])
            count = x[:, start:start + 32].shape[1]
            for i, (_, _, a, b) in enumerate(parameter_arrays(numpy_model, torch_model, gradients=True)):
                sums[i][0][:] += a * count / 242
                sums[i][1][:] += b * count / 242
        for expected, actual in zip(full, sums):
            np.testing.assert_allclose(expected[0], actual[0], atol=1e-14)
            np.testing.assert_allclose(expected[1], actual[1], atol=1e-14)

    def test_batch_schedule_has_shared_permutations_and_last_18_samples(self):
        first = compare_gradients.batch_schedule(242, 32, 100, seed=0)
        second = compare_gradients.batch_schedule(242, 32, 100, seed=0)
        self.assertEqual(len(first), 101)
        self.assertEqual([len(batch) for batch in first[:8]], [32] * 7 + [18])
        np.testing.assert_array_equal(np.sort(np.concatenate(first[:8])), np.arange(242))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_short_gd_preserves_parameter_and_gradient_agreement(self):
        with TemporaryDirectory() as tmp:
            frame = compare_gradients.run_case(
                DiagnosticConfig('short', widths=(4, 4), steps=10, batch_size=5),
                self.x, self.y, Path(tmp))
            checked = frame.loc[frame.quantity.isin(['gradient', 'parameter', 'logits', 'stable_bce'])]
            self.assertEqual(set(checked.status), {'pass'})
            self.assertEqual(frame.step.max(), 10)
            losses = pd.read_csv(Path(tmp) / 'losses.csv')
            self.assertEqual(len(losses), 11)
            self.assertEqual(set(losses.batch_samples), {2, 5})

    def test_nonfinite_and_exact_zeros_are_reported(self):
        result = compare_arrays(np.zeros(5), np.zeros(5))
        self.assertEqual(result['max_abs_error'], 0)
        self.assertEqual(result['max_normalized_error'], 0)
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(compare_arrays([0.], [np.inf])['status'], 'nonfinite')
        with TemporaryDirectory() as tmp, patch.object(compare_gradients, 'backward_pair',
                                                       side_effect=FloatingPointError('overflow')):
            frame = compare_gradients.run_case(DiagnosticConfig('bad', steps=1), self.x, self.y, Path(tmp))
            self.assertEqual(frame.iloc[0].status, 'nonfinite')
            self.assertEqual(frame.iloc[0].step, 0)
            self.assertIn('overflow', frame.iloc[0].detail)

    def test_checkpoints_report_cumulative_maxima_and_skip_unreached_states(self):
        frame = pd.DataFrame([
            {'step': step, 'quantity': quantity, 'max_abs_error': error, 'status': status}
            for step, quantity, error, status in (
                (0, 'gradient', 0.5, 'pass'), (0, 'parameter', 0., 'pass'),
                (1, 'gradient', 0.1, 'pass'), (1, 'parameter', 0.2, 'pass'),
                (2, 'gradient', 0.8, 'mismatch'), (2, 'parameter', 0.1, 'pass'))
        ])
        rows = compare_gradients.checkpoint_comparison(frame, checkpoints=(1, 2, 3))
        self.assertEqual(rows, [
            {'updates': 1, 'max_abs_gradient': 0.5, 'max_abs_parameter': 0.2, 'status': 'pass'},
            {'updates': 2, 'max_abs_gradient': 0.8, 'max_abs_parameter': 0.2, 'status': 'mismatch'},
        ])

    def test_load_cache_and_run_all_scripts_without_network(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'data.npz'
            np.savez(cache, x_train=self.x.T.astype(np.float32), y_train=self.y.T.astype(np.float32))
            x, y = load_data(cache)
            self.assertEqual(x.dtype, np.float64)
            np.testing.assert_array_equal(y, self.y)
            for module in (compare_logits, compare_bce, compare_gradients):
                groups = module.declare_groups()
                # Test rendering dispatch but not full-resolution export in every unit test.
                if module is compare_gradients:
                    groups = {group: tuple(replace(case, steps=2) for case in cases)
                              for group, cases in groups.items()}
                destination = root / module.__name__.split('.')[-1]
                with ExitStack() as stack:
                    stack.enter_context(patch.object(module, 'declare_groups', return_value=groups))
                    stack.enter_context(redirect_stdout(StringIO()))
                    if module is compare_gradients:
                        stack.enter_context(patch('matplotlib.pyplot.figure',
                                                  side_effect=AssertionError('Gradients must not create figures')))
                    else:
                        save = stack.enter_context(patch.object(module, 'save_figure'))
                    module.main(str(cache), str(destination))
                run, = destination.iterdir()
                self.assertFalse((run / 'metadata.json').exists())
                self.assertEqual(list(run.rglob('*.npz')), [])
                self.assertFalse((run / 'README.md').exists())
                self.assertFalse(pd.read_csv(run / 'summary.csv').empty)
                if module is compare_gradients:
                    self.assertEqual(len(pd.read_csv(run / 'comparison.csv')), 5)
                    self.assertEqual(list(run.rglob('*.png')), [])
                    self.assertEqual(list(run.rglob('*.pdf')), [])
                else:
                    self.assertGreater(save.call_count, 0)
                import matplotlib.pyplot as plt
                plt.close('all')


if __name__ == '__main__':
    unittest.main()
