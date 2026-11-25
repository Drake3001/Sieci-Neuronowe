"""Compare historical clipping with stable binary cross entropy on identical logits."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from lista2.reg_log import cost, sigmoid
from lista3.nn import BCEWithLogits
from .diagnostic_common import (
    COLORS, DEFAULT_DATA, DiagnosticConfig, build_pair, compare_arrays,
    error_axis, finish_run, forward_pair, load_data, plot_style, save_figure, start_run,
)


@dataclass(frozen=True)
class BCECase:
    name: str
    limit: float = 10.
    points: int = 401
    real_data: bool = False


def declare_groups():
    return {'moderate': (BCECase('moderate', limit=10.),),
            'extreme': (BCECase('extreme', limit=100.),),
            'real_logits': (BCECase('real_logits', real_data=True),)}


def loss_values(logits, targets):
    """Per-sample values and means, with the exact same float64 logits everywhere."""
    logits, targets = np.asarray(logits, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    legacy = cost(sigmoid(logits), targets)
    stable = np.logaddexp(0, logits) - targets * logits
    torch_values = nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(targets), reduction='none').numpy()
    # Also exercise the actual legacy class, not only a reimplementation of its formula.
    legacy_mean = BCEWithLogits().forward(logits.reshape(1, -1), targets.reshape(1, -1))
    return legacy, stable, torch_values, legacy_mean


def visualize_sweep(frame, group, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, target in enumerate((0, 1)):
        selected = frame.loc[frame.target == target]
        for column, label, color, linestyle in (
            ('legacy', 'NumPy - przycinanie', COLORS['numpy'], '-'),
            ('stable', 'NumPy - stabilna BCE', COLORS['stable'], '-.'),
            ('torch', 'PyTorch', COLORS['torch'], '--'),
        ):
            axes[row, 0].plot(selected.logit, selected[column], label=label,
                              color=color, linestyle=linestyle)
        axes[row, 0].set(xlabel='Logit', ylabel='BCE próbki', title=f'Etykieta y={target}')
        axes[row, 0].legend(fontsize=8)
        for column, label, color in (('legacy', 'Błąd historycznej BCE', COLORS['numpy']),
                                     ('stable', 'Błąd stabilnej BCE', COLORS['stable'])):
            axes[row, 1].plot(selected.logit, np.abs(selected[column] - selected.torch),
                              label=label, color=color)
        error_axis(axes[row, 1])
        axes[row, 1].set(xlabel='Logit', ylabel='Błąd względem PyTorch', title=f'Etykieta y={target}')
        axes[row, 1].legend(fontsize=8)
    title = {'moderate': 'zakres [-10, 10]', 'extreme': 'zakres [-100, 100]'}[group]
    fig.suptitle(f'BCE na identycznych logitach - {title}', fontweight='bold')
    save_figure(fig, output / 'figures', group)


def visualize_real(frame, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(['NumPy\nprzycinanie', 'NumPy\nstabilna BCE', 'PyTorch'],
                [frame.legacy.mean(), frame.stable.mean(), frame.torch.mean()],
                color=[COLORS['numpy'], COLORS['stable'], COLORS['torch']])
    axes[0].set(title='Średnia BCE', ylabel='BCE')
    limit = max(float((frame.legacy - frame.torch).abs().max()),
                float((frame.stable - frame.torch).abs().max()))
    bins = np.linspace(-limit * 1.1, limit * 1.1, 26) if limit else np.linspace(-.5, .5, 26)
    for column, label, color in (('legacy', 'Historyczna BCE', COLORS['numpy']),
                                 ('stable', 'Stabilna BCE', COLORS['stable'])):
        axes[1].hist(frame[column] - frame.torch, bins=bins, alpha=.55, label=label, color=color)
    axes[1].set(title='Różnice strat poszczególnych próbek', xlabel='BCE NumPy - BCE PyTorch', ylabel='Liczba próbek')
    axes[1].legend(fontsize=8)
    fig.suptitle('BCE - rzeczywiste logity sieci [25, 25]', fontweight='bold')
    save_figure(fig, output / 'figures', 'real_logits')


def main(data_path: str = DEFAULT_DATA, output_dir: str | None = None):
    """Compare legacy/stable BCE on moderate, extreme and real float64 logits."""
    torch.set_num_threads(1)
    x, y = load_data(data_path)
    groups = declare_groups()
    output = start_run('bce', output_dir)
    rows = []
    with plot_style():
        for group, cases in groups.items():
            for case in cases:
                if case.real_data:
                    numpy_model, torch_model = build_pair(DiagnosticConfig('real'), x.shape[0])
                    logits, _ = forward_pair(numpy_model, torch_model, x)
                    logits, targets = logits.reshape(-1), y.reshape(-1)
                else:
                    grid = np.linspace(-case.limit, case.limit, case.points)
                    logits = np.tile(grid, 2)
                    targets = np.repeat([0., 1.], len(grid))
                legacy, stable, candidate, legacy_mean = loss_values(logits, targets)
                frame = pd.DataFrame({'sample': np.arange(len(logits)), 'logit': logits,
                                      'target': targets, 'legacy': legacy,
                                      'stable': stable, 'torch': candidate})
                frame.to_csv(output / f'{case.name}_values.csv', index=False)
                for name, values, expected in (('legacy', legacy, False), ('stable', stable, True)):
                    # NumPy is the reference side of the documented error formula.
                    result = compare_arrays(values, candidate, expected=expected)
                    rows.append({'group': group, 'case': case.name, 'quantity': f'{name}_per_sample',
                                 'numpy_mean_bce': float(values.mean()), 'torch_mean_bce': float(candidate.mean()),
                                 **result})
                    rows.append({'group': group, 'case': case.name, 'quantity': f'{name}_mean',
                                 'numpy_mean_bce': legacy_mean if name == 'legacy' else float(values.mean()),
                                 'torch_mean_bce': float(candidate.mean()),
                                 **compare_arrays(legacy_mean if name == 'legacy' else values.mean(),
                                                  candidate.mean(), expected=expected)})
                if case.real_data:
                    visualize_real(frame, output)
                else:
                    visualize_sweep(frame, group, output)
    finish_run(output, rows)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
