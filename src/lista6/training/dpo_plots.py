"""Rebuild DPO plots from saved variant histories."""

import csv
import json
from pathlib import Path

from lista5.architecture.report import save_figure
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


METRICS = (('cross_entropy', 'Cross-entropy'), ('perplexity', 'Perplexity'))


def _test_groups(country):
    return (('all', 'Cały test'), ('country_only', f'Tylko {country}'), ('other', f'Bez {country}'))


def _read_history(path, axis):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = [f'test_{group}_{metric}' for group in ('all', 'country_only', 'other')
                   for metric in ('cross_entropy', 'perplexity')]
        if missing := set((axis, *columns)) - set(reader.fieldnames or ()):
            raise ValueError(f'{path}: missing columns {", ".join(sorted(missing))}')
        history = [{axis: int(row[axis]), **{key: float(row[key]) if row[key] else None for key in columns}}
                   for row in reader]
    if not history:
        raise ValueError(f'{path}: no history rows')
    return history


def _plot_histories(series, country, axis, output, *, size, probability=None):
    xlabel = 'Krok optymalizatora' if axis == 'step' else 'Epoka'
    title = 'Zbiór testowy' if probability is None else f'Zbiór testowy · preferencja {probability:.2%}'
    output.mkdir(parents=True, exist_ok=True)
    for metric, metric_label in METRICS:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, layout='constrained')
        for ax, (group, group_label) in zip(axes, _test_groups(country), strict=True):
            for label, history in series:
                ax.plot([row[axis] for row in history], [row[f'test_{group}_{metric}'] for row in history],
                        marker='o', label=label)
            ax.set(title=group_label, xlabel=xlabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis='y', alpha=.25)
        axes[0].set_ylabel(metric_label)
        if len(series) > 1:
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='outside lower center', ncols=min(3, len(series)))
        fig.suptitle(f'DPO — {metric_label} · {title} · {_pair_label(size)}')
        save_figure(fig, output / metric)


def _pair_label(size):
    return f'{size:,} par'.replace(',', ' ')


def _plot_group(history, selected, axis, group, title, output, *, early_end=None):
    output.mkdir(parents=True, exist_ok=True)
    xlabel = 'Krok optymalizatora' if axis == 'step' else 'Epoka'
    visible = history if early_end is None else [row for row in history if row[axis] <= early_end]
    for metric, metric_label in METRICS:
        key = f'test_{group}_{metric}'
        fig, ax = plt.subplots(figsize=(7.8, 4.3), layout='constrained')
        baseline = history[0][key]
        if metric == 'perplexity' and early_end is None:
            values = [row[key] for row in history if row[key] is not None]
            if values and min(values) > 0 and max(values) / min(values) >= 10:
                ax.set_yscale('log')
                metric_label = f'{metric_label} (skala log.)'
        if baseline is not None:
            ax.axhline(baseline, color='#737373', linewidth=1.1, linestyle=':',
                       label='Model bazowy', zorder=1)
        line, = ax.plot([row[axis] for row in visible], [row[key] for row in visible],
                        linewidth=1.8, label='Model dostrajany')
        for row in visible:
            if row[axis] == selected and row[key] is not None:
                ax.scatter(row[axis], row[key], facecolors='white', edgecolors=line.get_color(),
                           linewidths=1.5, s=48, zorder=4, label='Wybrany checkpoint')
        ax.set(xlabel=xlabel, ylabel=metric_label, title=title, xlim=(0, None))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.grid(axis='y', alpha=.23)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncols=min(3, len(handles)))
        suffix = '_early' if early_end is not None else ''
        save_figure(fig, output / f'{metric}{suffix}')


def plot_dpo_run(run_dir) -> Path:
    """Draw DPO figures separately for each training pool."""
    run = Path(run_dir).resolve()
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    axis = 'step' if config.get('max_steps') is not None else 'epoch'
    selected = {}
    summary = run / 'summary.csv'
    if summary.is_file():
        with summary.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if {'variant', axis} <= set(reader.fieldnames or ()):
                selected = {row['variant']: int(row[axis]) for row in reader if row[axis]}
    series = {}
    for variant in config['variants']:
        probability = variant['probability']
        size = variant['splits']['train']['pair_count']
        history = _read_history(run / variant['directory'] / 'history.csv', axis)
        series.setdefault(size, []).append((probability, history, selected.get(variant['directory'])))
    if not series:
        raise ValueError(f'{run}: no DPO variants')

    country = config['country']
    output = run / 'plots'
    for size, variants in sorted(series.items()):
        pool_dir = output / f'pairs_{size}' if len(series) > 1 else output
        overview = []
        for probability, history, step in variants:
            directory = pool_dir / f'p{probability}'
            label = f'{probability * 100:g}%'
            overview.append((label, history))
            _plot_histories([(label, history)], country, axis, directory, size=size, probability=probability)
            first_window_end = history[min(5, len(history) - 1)][axis]
            full_end = history[-1][axis]
            for group, group_label in _test_groups(country):
                title = f'{group_label} · preferencja {label} · {_pair_label(size)}'
                full_title = f'{title} · {full_end} kroków' if axis == 'step' else title
                _plot_group(history, step, axis, group, full_title, directory / group)
                if first_window_end < full_end:
                    early_title = f'{title} · początek treningu'
                    _plot_group(history, step, axis, group, early_title, directory / group,
                                early_end=first_window_end)
        _plot_histories(overview, country, axis, pool_dir, size=size)
    return output
