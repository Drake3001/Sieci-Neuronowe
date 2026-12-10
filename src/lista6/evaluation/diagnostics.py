"""Analyze character substitutions and stopping errors in saved predictions."""

from pathlib import Path

from lista5.architecture.report import save_figure
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from ..data.tokenizer import VOCAB
from .plots import _read_table


LETTERS = tuple(token for token in VOCAB if len(token) == 1)
END_LABELS = ('other', 'EOS')
MIN_SUPPORT = 100
BLUE = '#17658b'
GRAY = '#64748b'


def _conditional_matrix(counts):
    support = counts.sum(axis=1)
    return counts.div(support.where(support > 0), axis=0)


def _letter_metrics(letters, group):
    result = letters.groupby(group).agg(
        name_count=('sample_index', 'nunique'),
        token_count=('target', 'size'),
        accuracy=('correct', 'mean'),
        loss=('target_nll', 'mean'),
    )
    result['perplexity'] = np.exp(result['loss'])
    return result


def _diagnostic_tables(tokens):
    letters = tokens.loc[tokens['target'].isin(LETTERS)].copy()
    if letters.empty:
        raise ValueError('Brak liter docelowych w tabeli predykcji')
    letters['correct'] = letters['target'].eq(letters['prediction'])
    letters['name_length'] = letters['name'].str.len()
    letter_pairs = letters.loc[letters['prediction'].isin(LETTERS)]
    counts = pd.crosstab(letter_pairs['target'], letter_pairs['prediction']).reindex(
        index=LETTERS, columns=LETTERS, fill_value=0,
    )
    wrong = letter_pairs.loc[letter_pairs['target'].ne(letter_pairs['prediction'])]
    substitutions = (wrong.groupby(['target', 'prediction']).size().rename('count')
                     .reset_index().sort_values(
                         ['count', 'target', 'prediction'], ascending=[False, True, True],
                     ).reset_index(drop=True))

    target_end = tokens['target'].where(tokens['target'].eq('EOS'), 'other')
    prediction_end = tokens['prediction'].where(tokens['prediction'].eq('EOS'), 'other')
    end = pd.crosstab(target_end, prediction_end).reindex(
        index=END_LABELS, columns=END_LABELS, fill_value=0,
    )
    true_ends = int(end.loc['EOS'].sum())
    predicted_ends = int(end['EOS'].sum())
    correct_ends = int(end.loc['EOS', 'EOS'])
    end_metrics = pd.DataFrame([{
        'true_ends': true_ends,
        'predicted_ends': predicted_ends,
        'correct_ends': correct_ends,
        'premature_ends': int(end.loc['other', 'EOS']),
        'missed_ends': int(end.loc['EOS', 'other']),
        'precision': correct_ends / predicted_ends if predicted_ends else np.nan,
        'recall': correct_ends / true_ends if true_ends else np.nan,
    }])

    return {
        'letter_confusion_counts': counts,
        'letter_confusion_shares': _conditional_matrix(counts),
        'letter_substitutions': substitutions,
        'letters_by_position': _letter_metrics(letters, 'position'),
        'letters_by_name_length': _letter_metrics(letters, 'name_length'),
        'eos_confusion_counts': end,
        'eos_confusion_shares': _conditional_matrix(end),
        'eos_metrics': end_metrics,
    }


def _count_label(value):
    return f'{value:,.0f}'.replace(',', ' ')


def _percent_label(value):
    return f'{value:.1%}'.replace('.', ',') if pd.notna(value) else '—'


def _plot_letters(matrix, substitutions, output):
    fig, (heatmap, ranking) = plt.subplots(
        1, 2, figsize=(11, 5.6), width_ratios=(1.35, 1), layout='constrained',
    )
    scale_max = max(.1, matrix.max().max()) if matrix.notna().any().any() else 1
    image = heatmap.imshow(matrix, cmap='Blues', vmin=0, vmax=scale_max, interpolation='nearest')
    heatmap.set_xticks(range(len(LETTERS)), LETTERS)
    heatmap.set_yticks(range(len(LETTERS)), LETTERS)
    heatmap.tick_params(length=0, labelsize=8)
    heatmap.set(title='Udział w predykcjach literowych',
                xlabel='Litera przewidziana', ylabel='Litera docelowa')
    fig.colorbar(image, ax=heatmap, format=PercentFormatter(1), shrink=.85)

    top = substitutions.head(10)
    ranking.set(title='Najczęstsze zamiany liter', xlabel='Liczba pomyłek')
    if top.empty:
        ranking.text(.5, .5, 'Brak zamian liter', transform=ranking.transAxes, ha='center')
    else:
        labels = top['target'] + ' → ' + top['prediction']
        bars = ranking.barh(labels, top['count'], color=BLUE)
        ranking.invert_yaxis()
        ranking.set_xlim(0, top['count'].max() * 1.24)
        ranking.bar_label(bars, labels=[_count_label(count) for count in top['count']], padding=4)
    ranking.xaxis.set_major_formatter(FuncFormatter(lambda value, _: _count_label(value)))
    ranking.grid(axis='x', alpha=.2)
    ranking.set_axisbelow(True)
    fig.suptitle('Predykcja następnej litery — macierz pomyłek')
    save_figure(fig, output / 'letter_confusion')


def _plot_breakdown(table, *, title, xlabel, support_column, support_label, metrics, output):
    fig, axes = plt.subplots(
        len(metrics) + 1, 1, figsize=(8.5, 2.2 * (len(metrics) + 1)), sharex=True,
        layout='constrained', gridspec_kw={'height_ratios': [2] * len(metrics) + [1]},
    )
    low = table[support_column] < MIN_SUPPORT
    for ax, (metric, label) in zip(axes[:-1], metrics, strict=True):
        ax.plot(table.index, table[metric], color=BLUE, linewidth=1.6)
        ax.scatter(table.index[~low], table.loc[~low, metric], color=BLUE, s=22, zorder=3)
        if low.any():
            ax.scatter(table.index[low], table.loc[low, metric], facecolors='white', edgecolors=BLUE,
                       s=26, zorder=3)
        ax.set_ylabel(label)
        if metric == 'accuracy':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax = axes[-1]
    ax.bar(table.index, table[support_column], color=GRAY, width=.65)
    ax.set(yscale='log', ylabel=f'{support_label}\n(skala log.)', xlabel=xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    if low.any():
        fig.suptitle(f'{title}\nPuste znaczniki: grupy poniżej {MIN_SUPPORT} obserwacji')
    else:
        fig.suptitle(title)
    save_figure(fig, output)


def _plot_eos(counts, shares, metrics, output):
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(8, 3.8), width_ratios=(1.25, 1), layout='constrained')
    image = ax.imshow(shares, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks((0, 1), ('Inny token', 'EOS'))
    ax.set_yticks((0, 1), ('Inny token', 'EOS'))
    ax.set(xlabel='Token przewidziany', ylabel='Token docelowy')
    for i, target in enumerate(END_LABELS):
        for j, prediction in enumerate(END_LABELS):
            share = shares.loc[target, prediction]
            annotation = f'{_count_label(counts.loc[target, prediction])}\n{_percent_label(share)}'
            ax.text(j, i, annotation, ha='center', va='center', color='white' if share > .55 else '#162c3c')
    fig.colorbar(image, ax=ax, format=PercentFormatter(1), shrink=.75)
    row = metrics.iloc[0]
    detail.axis('off')
    detail.text(.04, .79, f'Precyzja EOS: {_percent_label(row["precision"])}\n'
                         f'Czułość EOS: {_percent_label(row["recall"])}',
                transform=detail.transAxes, va='top', fontsize=12, linespacing=1.6)
    detail.text(.04, .43, f'Przedwczesne EOS: {_count_label(row["premature_ends"])}\n'
                         f'Pominięte EOS: {_count_label(row["missed_ends"])}',
                transform=detail.transAxes, va='top', linespacing=1.6)
    fig.suptitle('Przewidywanie końca imienia')
    save_figure(fig, output / 'eos')


def diagnose_checkpoint(checkpoint_test_dir) -> Path:
    """Write detailed plots and CSV tables using the checkpoint's test predictions."""
    directory = Path(checkpoint_test_dir).resolve()
    path = directory / 'predictions.csv'
    tokens = _read_table(path, ('sample_index', 'name', 'position', 'target', 'prediction', 'target_nll'))
    if not tokens['target'].isin((*LETTERS, 'EOS')).all() or not tokens['prediction'].isin(VOCAB).all():
        raise ValueError(f'{path}: nieprawidłowy token docelowy lub przewidziany')
    tables = _diagnostic_tables(tokens)
    output = directory / 'diagnostics'
    output.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=name not in ('letter_substitutions', 'eos_metrics'))
    _plot_letters(tables['letter_confusion_shares'], tables['letter_substitutions'], output)
    _plot_breakdown(tables['letters_by_position'], title='Trafność liter według pozycji',
                    xlabel='Pozycja litery (0 = po BOS)', support_column='token_count',
                    support_label='Liczba liter', metrics=(('accuracy', 'Trafność'),),
                    output=output / 'by_position')
    _plot_breakdown(tables['letters_by_name_length'], title='Predykcja liter według długości imienia',
                    xlabel='Długość imienia', support_column='name_count', support_label='Liczba imion',
                    metrics=(('accuracy', 'Trafność'), ('perplexity', 'Perplexity')),
                    output=output / 'by_name_length')
    _plot_eos(tables['eos_confusion_counts'], tables['eos_confusion_shares'], tables['eos_metrics'], output)
    return output
