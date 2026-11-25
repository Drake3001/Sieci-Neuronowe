"""Forward comparison: isolate initialization, precision and architecture."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator

from .diagnostic_common import (
    COLORS, DEFAULT_DATA, TOLERANCES, DiagnosticConfig, build_pair, compare_arrays,
    error_axis, finish_run, forward_pair, load_data, plot_style, save_figure,
    start_run,
)


def declare_groups():
    base = DiagnosticConfig('shared_float64')
    return {
        'alignment': (
            replace(base, name='independent_mixed', shared_weights=False, torch_dtype='float32'),
            replace(base, name='shared_mixed', torch_dtype='float32'), base,
        ),
        'architecture': (
            replace(base, name='linear', widths=()),
            replace(base, name='one_hidden', widths=(25,)),
            replace(base, name='three_hidden', widths=(25, 25, 25)),
        ),
        'large_initialization': (replace(base, name='hidden_std_10', widths=(25,), hidden_std=10.),),
    }


LABELS = {
    'independent_mixed': 'Niezależne wagi; NumPy float64, PyTorch float32',
    'shared_mixed': 'Wspólne wagi; NumPy float64, PyTorch float32',
    'shared_float64': 'Wspólne wagi; oba modele float64',
    'linear': 'Model liniowy', 'one_hidden': 'Jedna warstwa [25]',
    'three_hidden': 'Trzy warstwy [25, 25, 25]',
    'hidden_std_10': 'Jedna warstwa [25], std=10; wyjście std=0.01',
}


def visualize(group, cases, values, output):
    fig, axes = plt.subplots(len(cases), 2, figsize=(10, 3 * len(cases) + .6), squeeze=False)
    for (scatter, errors), config in zip(axes, cases):
        reference, candidate = values[config.name]
        scatter.scatter(reference, candidate, s=12, color=COLORS['torch'], alpha=.65)
        low, high = min(reference.min(), candidate.min()), max(reference.max(), candidate.max())
        margin = max((high - low) * .05, 1e-12)
        scatter.plot([low - margin, high + margin], [low - margin, high + margin],
                     color=COLORS['numpy'], linestyle='--', label='Równość logitów')
        scatter.set(xlabel='Logit NumPy', ylabel='Logit PyTorch', title=LABELS[config.name])
        scatter.ticklabel_format(style='sci', axis='both', scilimits=(-3, 3), useOffset=False)
        scatter.xaxis.set_major_locator(MaxNLocator(5))
        scatter.legend(fontsize=8)
        atol, rtol = TOLERANCES[config.torch_dtype]
        errors.plot(np.abs(candidate - reference), color=COLORS['torch'], label='Błąd bezwzględny')
        errors.plot(atol + rtol * np.abs(reference), color='#555555', linestyle='--', label='Tolerancja')
        error_axis(errors)
        errors.set(xlabel='Numer próbki treningowej', ylabel='Błąd logitu', title=LABELS[config.name])
        errors.legend(fontsize=8)
    title = {'alignment': 'wyrównanie warunków', 'architecture': 'architektura',
             'large_initialization': 'duża inicjalizacja'}[group]
    fig.suptitle(f'Porównanie logitów - {title}', fontweight='bold')
    save_figure(fig, output / 'figures', group)


def main(data_path: str = DEFAULT_DATA, output_dir: str | None = None):
    """Compare seven selected forward cases and export CSV, PNG and PDF."""
    torch.set_num_threads(1)
    x, y = load_data(data_path)
    groups = declare_groups()
    output = start_run('logits', output_dir)
    rows = []
    with plot_style():
        for group, cases in groups.items():
            values = {}
            for config in cases:
                numpy_model, torch_model = build_pair(config, x.shape[0])
                directory = output / group / config.name
                directory.mkdir(parents=True)
                reference, candidate = forward_pair(numpy_model, torch_model, x)
                comparison = compare_arrays(reference, candidate, config.torch_dtype,
                                            expected=config.shared_weights)
                rows.append({'group': group, 'case': config.name, 'quantity': 'logits', **comparison})
                a, b = reference.reshape(-1), candidate.reshape(-1)
                values[config.name] = (a, b)
                atol, rtol = TOLERANCES[config.torch_dtype]
                pd.DataFrame({'sample': np.arange(len(a)), 'numpy_logit': a, 'torch_logit': b,
                              'abs_error': np.abs(a - b),
                              'normalized_error': np.abs(a - b) / (atol + rtol * np.abs(a))}).to_csv(
                                  directory / 'logits.csv', index=False)
            visualize(group, cases, values, output)
    finish_run(output, rows)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
