"""Rebuild PNG and PDF figures from saved architecture runs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


CNN_BASELINE_ID = 'cnn_baseline'
CNN_BASELINE_COLOR = '#2455a4'


def save_figure(fig, path):
    try:
        for extension in ('png', 'pdf'):
            fig.savefig(path.with_suffix(f'.{extension}'), dpi=300, bbox_inches='tight')
    finally:
        plt.close(fig)


def plot_history(series, title, destination, *, restart_epoch=None,
                 metrics=(('loss', 'Cross-entropy'), ('accuracy', 'Accuracy'), ('f1', 'Macro F1'))):
    destination.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap('tab20').colors[2:]
    for metric, axis_label in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True,
                                 layout='constrained')
        axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
        for index, (label, history, style) in enumerate(series):
            color = CNN_BASELINE_COLOR if style == '--' else colors[(2 * index + index // 9) % 18]
            for ax, split, split_label in zip(
                axes, ('train', 'validation'), ('Trening', 'Walidacja')
            ):
                ax.set(title=split_label, xlabel='Epoka')
                ax.grid(alpha=.2)
                values = history[f'{split}_{metric}']
                if values.notna().any():
                    ax.plot(history['epoch'], values, linestyle=style, color=color,
                            marker='.' if len(history) == 1 else None, label=label)
        if restart_epoch is not None:
            for ax in axes:
                ax.axvline(restart_epoch, color='#475569', linestyle=':', linewidth=1.2,
                           label=f'Restart AdamW po epoce {restart_epoch}')
        axes[0].set_ylabel(axis_label)
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            axes[1].legend(handles, labels, loc='best', fontsize=8)
        fig.suptitle(title)
        save_figure(fig, destination / metric)


def load_histories(run_dir):
    summary = pd.read_csv(run_dir / 'summary.csv', dtype={'variant_id': str, 'seed': str})
    for run in summary.itertuples(index=False):
        folder = run_dir / 'runs' / run.variant_id / run.seed
        yield run, pd.read_csv(folder / 'history.csv')


def reference_curves(run_dir, candidate, config):
    other = json.loads((candidate / 'config.json').read_text())
    if CNN_BASELINE_ID not in {item['id'] for item in other['variants']}:
        raise ValueError('brak przebiegu cnn_baseline')
    keys = ('dataset', 'classes', 'normalization', 'optimizer', 'weight_decay', 'loss', 'device')
    differences = [key for key in keys if config[key] != other[key]]
    for key in ('epochs', 'batch_size', 'learning_rate', 'split_seed'):
        if config['training'][key] != other['training'][key]:
            differences.append(f'training.{key}')
    with (np.load(run_dir / 'split_indices.npz') as current,
          np.load(candidate / 'split_indices.npz') as reference):
        if any(not np.array_equal(current[key], reference[key]) for key in ('train', 'validation')):
            differences.append('split_indices')
    if differences:
        raise ValueError(f'niezgodne ustawienia: {", ".join(differences)}')
    epochs = config['training']['epochs']
    seeds = {str(seed) for seed in config['training']['seeds']}
    curves = {
        run.seed: (f'Baseline CNN [seed {run.seed}]', history, '--')
        for run, history in load_histories(candidate)
        if run.variant_id == CNN_BASELINE_ID and run.status == 'completed' and run.seed in seeds
        and history['epoch'].tolist() == list(range(epochs + 1))
    }
    if seeds != curves.keys():
        raise ValueError(f'brak pełnych przebiegów baseline’u dla seedów: {", ".join(sorted(seeds - curves.keys()))}')
    return curves


def find_reference(run_dir, config, baseline_dir):
    explicit = Path(baseline_dir).resolve() if baseline_dir else None
    candidates = (explicit,) if explicit else sorted(run_dir.parent.iterdir(), reverse=True)
    for candidate in candidates:
        if candidate == run_dir and not explicit:
            continue
        if not explicit and not (candidate / 'config.json').is_file():
            continue
        try:
            return reference_curves(run_dir, candidate, config)
        except (OSError, KeyError, ValueError) as exc:
            if explicit:
                raise ValueError(f'Baseline CNN {candidate}: {exc}') from exc
    return {}


def generate_report(run_dir, *, cnn_baseline_dir=None, output_dir=None):
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir) if output_dir is not None else run_dir
    config = json.loads((run_dir / 'config.json').read_text())
    groups = pd.read_csv(run_dir / 'groups.csv', dtype=str)
    has_comparisons = (groups['variant_id'] != CNN_BASELINE_ID).any()
    reference = find_reference(run_dir, config, cnn_baseline_dir) if has_comparisons else {}
    if has_comparisons and not reference and CNN_BASELINE_ID not in groups['variant_id'].values:
        print('Brak zgodnego baseline’u CNN. Możesz wskazać go przez --cnn-baseline-dir.')

    series_by_id = {}
    for run, history in load_histories(run_dir):
        if history.empty:
            continue
        is_baseline = run.variant_id == CNN_BASELINE_ID
        label = f'{"Baseline CNN" if is_baseline else run.label} [seed {run.seed}]'
        if run.status == 'failed':
            label += ' (przerwany)'
        series = (label, history, '--' if is_baseline else '-')
        series_by_id.setdefault(run.variant_id, []).append(series)
        paired = [reference[run.seed]] if not is_baseline and run.seed in reference else []
        plot_history(paired + [series], label, output / 'runs' / run.variant_id / run.seed / 'plots')

    for group, rows in groups.groupby('group_id', sort=False):
        series = [curve for variant in rows['variant_id']
                  for curve in series_by_id.get(variant, ())]
        if CNN_BASELINE_ID not in rows['variant_id'].values:
            series = (series_by_id.get(CNN_BASELINE_ID) or list(reference.values())) + series
        if series:
            plot_history(series, rows['factor'].iloc[0], output / 'groups' / group / 'plots')
