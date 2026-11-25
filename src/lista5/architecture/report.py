"""Rebuild PNG and PDF figures from saved architecture runs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


def save_figure(fig, path):
    try:
        for extension in ('png', 'pdf'):
            fig.savefig(path.with_suffix(f'.{extension}'), dpi=300, bbox_inches='tight')
    finally:
        plt.close(fig)


def plot_history(series, title, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for metric, axis_label in [('loss', 'Cross-entropy'), ('accuracy', 'Accuracy'),
                               ('f1', 'Macro F1')]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True,
                                 layout='constrained')
        axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
        for index, (label, history, style) in enumerate(series):
            color = plt.get_cmap('tab20')((index * 2 + index // 10) % 20)
            for ax, split, split_label in zip(
                axes, ('train', 'validation'), ('Trening', 'Walidacja')
            ):
                ax.set(title=split_label, xlabel='Epoka')
                ax.grid(alpha=.2)
                values = history[f'{split}_{metric}']
                if values.notna().any():
                    ax.plot(history['epoch'], values, linestyle=style, color=color,
                            marker='.' if len(history) == 1 else None, label=label)
        axes[0].set_ylabel(axis_label)
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            axes[1].legend(handles, labels, loc='best', fontsize=8)
        fig.suptitle(title)
        save_figure(fig, destination / metric)


def generate_report(run_dir):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'config.json').read_text())
    summary = pd.read_csv(run_dir / 'summary.csv', dtype={'variant_id': str, 'seed': str})
    groups = pd.read_csv(run_dir / 'groups.csv', dtype=str)
    baseline = config['baseline']
    reference = None
    if baseline['status'] in ('comparable', 'different_conditions'):
        label = ('MLP (lista 4)' if baseline['status'] == 'comparable'
                 else 'MLP (lista 4, inne warunki)')
        reference = (label, pd.read_csv(run_dir / 'baseline_history.csv'), '--')

    series_by_id = {}
    for run in summary.itertuples(index=False):
        folder = run_dir / 'runs' / run.variant_id / run.seed
        history = pd.read_csv(folder / 'history.csv')
        if history.empty:
            continue
        label = f'{run.label} [seed {run.seed}]'
        if run.status == 'failed':
            label += ' (przerwany)'
        series = (label, history, '-')
        series_by_id.setdefault(run.variant_id, []).append(series)
        plot_history([series], label, folder / 'plots')

    for group, rows in groups.groupby('group_id', sort=False):
        series = [curve for variant in rows['variant_id']
                  for curve in series_by_id.get(variant, ())]
        if reference is not None:
            series.append(reference)
        if series:
            plot_history(series, rows['factor'].iloc[0], run_dir / 'groups' / group / 'plots')
