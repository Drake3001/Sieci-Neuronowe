"""Compare gradients and parameters over 10,000 synchronized GD updates."""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from lista3.nn import GradientDescent
from .diagnostic_common import (
    DEFAULT_DATA, DiagnosticConfig, backward_pair, build_pair, compare_arrays,
    finish_run, load_data, parameter_arrays,
    start_run,
)


def declare_groups():
    base = DiagnosticConfig('full_batch', steps=10_000)
    return {
        'reference': (base,),
        'batching': (replace(base, name='batch_1', batch_size=1),
                     replace(base, name='batch_32', batch_size=32)),
        'large_initialization': (replace(base, name='hidden_std_10', widths=(25,), hidden_std=10.),),
        'precision': (replace(base, name='mixed_precision', torch_dtype='float32'),),
    }


def batch_schedule(sample_count, batch_size, steps, seed=0):
    """Same permutations for both models; retain the final short batch."""
    if sample_count < 1 or steps < 0 or (batch_size is not None and batch_size < 1):
        raise ValueError('Niepoprawna liczba próbek, kroków lub wielkość batcha')
    batch = min(batch_size or sample_count, sample_count)
    rng, schedule = np.random.default_rng(seed), []
    while len(schedule) <= steps:
        indices = rng.permutation(sample_count) if batch < sample_count else np.arange(sample_count)
        schedule.extend(indices[start:start + batch].copy() for start in range(0, sample_count, batch))
    return schedule[:steps + 1]


def run_case(config, x, y, directory):
    directory.mkdir(parents=True, exist_ok=True)
    numpy_model, torch_model = build_pair(config, x.shape[0])
    numpy_optimizer = GradientDescent()
    torch_optimizer = torch.optim.SGD(torch_model.parameters(), lr=config.learning_rate, momentum=0)
    schedule = batch_schedule(x.shape[1], config.batch_size, config.steps, config.seed)
    rows, loss_rows = [], []
    for step in range(config.steps + 1):
        row_start = len(rows)
        indices = schedule[step]
        batch_x, batch_y = x[:, indices], y[:, indices]
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                reference, candidate, legacy_loss, torch_loss = backward_pair(
                    numpy_model, torch_model, batch_x, batch_y)
            stable_loss = float(np.mean(np.logaddexp(0, reference) - batch_y * reference))
            loss_rows.append({'step': step, 'batch_samples': len(indices),
                              'numpy_legacy_loss': legacy_loss, 'numpy_stable_loss': stable_loss,
                              'torch_loss': torch_loss})
            for quantity, a, b, expected in (
                ('logits', reference, candidate, True),
                ('legacy_bce', legacy_loss, torch_loss, False),
                ('stable_bce', stable_loss, torch_loss, True),
            ):
                rows.append({'step': step, 'layer': 0, 'kind': '', 'quantity': quantity,
                             **compare_arrays(a, b, config.torch_dtype, expected=expected)})
            for gradients, quantity in ((True, 'gradient'), (False, 'parameter')):
                for layer, kind, a, b in parameter_arrays(numpy_model, torch_model, gradients=gradients):
                    rows.append({'step': step, 'layer': layer, 'kind': kind, 'quantity': quantity,
                                 **compare_arrays(a, b, config.torch_dtype)})
            if any(row['status'] == 'nonfinite' for row in rows[row_start:]):
                break
            if step < config.steps:
                numpy_model.step(config.learning_rate, optimizer=numpy_optimizer)
                torch_optimizer.step()
        except (ValueError, FloatingPointError) as error:
            rows.append({'step': step, 'layer': 0, 'kind': '', 'quantity': 'execution',
                         'status': 'nonfinite', 'detail': str(error), 'finite': False,
                         'max_abs_error': float('inf'), 'max_normalized_error': float('inf')})
            break
    frame = pd.DataFrame(rows)
    pd.DataFrame(loss_rows).to_csv(directory / 'losses.csv', index=False)
    return frame


def checkpoint_comparison(frame, checkpoints=(100, 1000, 10_000)):
    """Maximum errors over states 0..checkpoint, not only at the endpoint."""
    rows = []
    for updates in checkpoints:
        if updates > frame.step.max():
            continue
        selected = frame.loc[frame.step <= updates]
        gradients = selected.loc[selected.quantity == 'gradient']
        parameters = selected.loc[selected.quantity == 'parameter']
        failures = selected.loc[selected.status.isin(['mismatch', 'nonfinite'])]
        rows.append({
            'updates': updates,
            'max_abs_gradient': gradients.max_abs_error.max(),
            'max_abs_parameter': parameters.max_abs_error.max(),
            'status': ('nonfinite' if 'nonfinite' in failures.status.values else
                       'mismatch' if len(failures) else 'pass'),
        })
    return rows


def main(data_path: str = DEFAULT_DATA, output_dir: str | None = None):
    """Compare five cases for 10,000 shared GD updates; export numeric tables only."""
    torch.set_num_threads(1)
    x, y = load_data(data_path)
    groups = declare_groups()
    output = start_run('gradients', output_dir)
    summaries, comparisons, checkpoints = [], [], []
    for group, cases in groups.items():
        for config in cases:
            directory = output / group / config.name
            frame = run_case(config, x, y, directory)
            frame.insert(0, 'case', config.name)
            frame.insert(0, 'group', group)
            frame.to_csv(directory / 'steps.csv', index=False)
            for row in checkpoint_comparison(frame):
                checkpoints.append({'case': config.name, **row})
            failures = frame.loc[frame.status.isin(['mismatch', 'nonfinite'])]
            first = int(failures.step.min()) if len(failures) else None
            for (quantity, layer, kind), selected in frame.groupby(['quantity', 'layer', 'kind']):
                statuses = selected.status.tolist()
                status = next((value for value in ('nonfinite', 'mismatch', 'reference_only')
                               if value in statuses), 'pass')
                summaries.append({'group': group, 'case': config.name, 'quantity': quantity,
                                  'layer': int(layer), 'kind': kind,
                                  'max_abs_error': selected.max_abs_error.max(),
                                  'max_normalized_error': selected.max_normalized_error.max(),
                                  'status': status, 'first_problem_step': first,
                                  'observed_updates': int(frame.step.max()),
                                  'requested_updates': config.steps})
            comparison = {'case': config.name, 'torch_dtype': config.torch_dtype}
            for quantity, kind, column in (
                ('gradient', 'weight', 'max_abs_dW'), ('gradient', 'bias', 'max_abs_db'),
                ('parameter', 'weight', 'max_abs_W'), ('parameter', 'bias', 'max_abs_b'),
            ):
                selected = frame.loc[(frame.quantity == quantity) & (frame.kind == kind)]
                comparison[column] = selected.max_abs_error.max()
            comparison.update(status='nonfinite' if 'nonfinite' in failures.status.values else
                              'mismatch' if len(failures) else 'pass',
                              first_problem_step=first, observed_updates=int(frame.step.max()))
            comparisons.append(comparison)
    table = pd.DataFrame(comparisons)
    table.to_csv(output / 'comparison.csv', index=False)
    print(table.to_string(index=False, float_format=lambda value: f'{value:.3e}'))
    checkpoint_table = pd.DataFrame(checkpoints, columns=[
        'case', 'updates', 'max_abs_gradient', 'max_abs_parameter', 'status'])
    checkpoint_table.to_csv(output / 'checkpoints.csv', index=False)
    print(checkpoint_table.to_string(index=False, float_format=lambda value: f'{value:.3e}'))
    finish_run(output, summaries)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
