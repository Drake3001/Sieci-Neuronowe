"""Rebuild test comparison figures from an existing evaluation run."""

from pathlib import Path

from lista5.architecture.report import save_figure
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import pandas as pd


GROUPS = (
    ('by_position', 'position', 'Pozycja tokena (0 = po BOS)'),
    ('by_name_length', 'name_length', 'Długość imienia'),
)


def _read_table(path, required):
    table = pd.read_csv(path)
    if missing := set(required) - set(table.columns):
        raise ValueError(f'{path}: brak kolumn {", ".join(sorted(missing))}')
    if table.empty:
        raise ValueError(f'{path}: tabela jest pusta')
    return table


def _model_labels(summary):
    labels = summary['checkpoint'].map(lambda checkpoint: Path(checkpoint).parent.name)
    repeats = labels.duplicated(keep=False)
    labels.loc[repeats] += ' [' + summary.loc[repeats, 'directory'].str.split('_', n=1).str[0] + ']'
    return labels


def _plot_summary(summary, colors, output, *, training_run=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, max(3.2, 1.4 + 0.39 * len(summary))),
                             sharey=True, layout='constrained')
    for ax, metric, title, scale, unit in (
        (axes[0], 'perplexity', 'Perplexity', 1, ''),
        (axes[1], 'accuracy', 'Trafność', 100, '%'),
    ):
        values = summary[metric] * scale
        bars = ax.barh(summary['label'], values, color=colors)
        ax.bar_label(bars, labels=[f'{value:.2f}{unit}' for value in values], padding=4, fontsize=9)
        ax.set(title=title, xlim=(0, max(1, values.max() * 1.17)))
        ax.xaxis.grid(alpha=.22)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    axes[1].xaxis.set_major_formatter(PercentFormatter(100))
    title = 'Zbiór testowy — porównanie checkpointów'
    fig.suptitle(f'{title}\nTrening {training_run}' if training_run else title)
    save_figure(fig, output / 'summary')


def _plot_group(series, key, title, colors, output_path, training_run):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, layout='constrained',
                             gridspec_kw={'height_ratios': (2, 2, 1)})
    styles = ('-', '--', '-.', ':')
    for index, ((label, table), color) in enumerate(zip(series, colors, strict=True)):
        style = dict(color=color, linestyle=styles[index % len(styles)], marker='o', markersize=3)
        axes[0].plot(table[key], table['perplexity'], label=label, **style)
        axes[1].plot(table[key], table['accuracy'], **style)
    counts = series[0][1]
    axes[2].bar(counts[key], counts['token_count'], color='#64748b', width=.65)
    axes[0].set_ylabel('Perplexity')
    axes[1].set_ylabel('Trafność')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set(ylabel='Liczba tokenów\n(skala log.)', yscale='log', xlabel=title)
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=min(5, len(series)), fontsize=9)
    fig.suptitle(f'Zbiór testowy — {title}\nTrening {training_run}')
    save_figure(fig, output_path)


def _normalized_confusion(counts):
    totals = counts.sum(axis=1)
    counts = counts.loc[totals > 0]
    unused_specials = [token for token in ('PAD', 'BOS') if token in counts and counts[token].sum() == 0]
    counts = counts.drop(columns=unused_specials)
    return counts.div(totals.loc[counts.index], axis=0)


def _load_confusion(run, checkpoint):
    path = run / checkpoint / 'confusion_matrix.csv'
    matrix = _normalized_confusion(_read_table(path, ('target',)).set_index('target'))
    if matrix.empty:
        raise ValueError(f'{path}: brak ocenionych tokenów')
    return matrix


def _plot_confusion(matrix, label, output):
    fig, ax = plt.subplots(figsize=(9, 7.5), layout='constrained')
    image = ax.imshow(matrix.to_numpy(), cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set(xlabel='Token przewidziany', ylabel='Token docelowy', title=f'Macierz pomyłek — {label}')
    fig.colorbar(image, ax=ax, format=PercentFormatter(1), label='Udział w tokenach docelowych')
    save_figure(fig, output / 'confusion_matrix')


def plot_test_run(run_dir, *, output_dir=None, confusion_model=None) -> Path:
    """Plot an overview and separate test figures for each original training run."""
    run = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else run / 'plots'
    summary = _read_table(run / 'summary.csv', ('directory', 'checkpoint', 'perplexity', 'accuracy'))
    summary['training_run'] = summary['checkpoint'].map(lambda checkpoint: str(Path(checkpoint).parent.parent))
    run_order = summary['training_run'].drop_duplicates()
    summary = summary.sort_values('perplexity', kind='stable').set_index('directory', drop=False)
    summary['label'] = _model_labels(summary)
    selected = summary.index[0] if confusion_model is None else confusion_model
    if selected not in summary.index:
        raise ValueError(f'{run / "summary.csv"}: nieznany checkpoint {selected!r}')
    run_groups = [(source, summary.loc[summary['training_run'] == source].copy()) for source in run_order]
    best_by_run = {source: group.index[0] for source, group in run_groups}
    matrices = {key: _load_confusion(run, key) for key in dict.fromkeys((selected, *best_by_run.values()))}

    breakdowns = {}
    for filename, key, _ in GROUPS:
        breakdowns[filename] = {
            directory: _read_table(run / directory / f'{filename}.csv',
                                   (key, 'token_count', 'perplexity', 'accuracy')).sort_values(key)
            for directory in summary.index
        }

    output.mkdir(parents=True, exist_ok=True)
    palette = plt.get_cmap('tab10').colors
    colors = {directory: palette[i % len(palette)] for i, directory in enumerate(summary.index)}
    _plot_summary(summary, list(colors.values()), output)
    _plot_confusion(matrices[selected], summary.loc[selected, 'label'], output)
    for number, (source, group) in enumerate(run_groups, 1):
        run_name = Path(source).name or 'training'
        destination = output / 'by_run' / f'{number:02d}_{run_name}'
        destination.mkdir(parents=True, exist_ok=True)
        group['label'] = _model_labels(group)
        group_colors = [colors[directory] for directory in group.index]
        _plot_summary(group, group_colors, destination, training_run=run_name)
        for filename, key, title in GROUPS:
            series = [(row.label, breakdowns[filename][row.directory]) for row in group.itertuples(index=False)]
            _plot_group(series, key, title, group_colors, destination / filename, run_name)
        best = best_by_run[source]
        _plot_confusion(matrices[best], group.loc[best, 'label'], destination)
    return output
