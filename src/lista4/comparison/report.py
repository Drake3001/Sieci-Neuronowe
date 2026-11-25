"""Publication figures and provenance tables from saved lista3/lista4 results."""

from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .report_data import Case, expected_cases, match_results
from lista4.shared.plot_export import save_individual_panels


STYLES = {
    'NumPy': {'color': '#2463A5', 'linestyle': '-'},
    'PyTorch': {'color': '#D76718', 'linestyle': '--'},
}
TITLES = {
    'width': 'Szerokość warstwy ukrytej', 'normalization': 'Standaryzacja danych',
    'depth': 'Głębokość - 10 000 epok', 'depth_30000': 'Głębokość - 30 000 epok',
    'models_normalized': 'Modele - dane standaryzowane', 'models_raw': 'Modele - dane bez standaryzacji',
    'batching': 'Batchowanie', 'initialization': 'Inicjalizacja warstw ukrytych',
    'optimizer': 'GD i Adam - jedna warstwa', 'optimizer_depth_2': 'GD i Adam - dwie warstwy',
    'optimizer_depth_3': 'GD i Adam - trzy warstwy',
    'initialization_output': 'Inicjalizacja warstwy wyjściowej',
}


def _empty(ax, message='Brak ukończonych, dopasowanych par'):
    ax.text(.5, .5, message, ha='center', va='center', transform=ax.transAxes,
            color='#666666', wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def _finish(fig, title, *, legend=True, markers=None):
    fig.suptitle(title, fontsize=13, fontweight='bold')
    if legend:
        handles = [Line2D([], [], **style) for style in STYLES.values()]
        if markers is not None:
            handles = [Line2D([], [], color=style['color'], marker=marker, linestyle='None')
                       for style, marker in zip(STYLES.values(), markers)]
        fig.legend(handles, list(STYLES),
                   loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .003))
    fig.tight_layout(rect=(0, .045 if legend else .01, 1, .96))


def _save(fig, directory, name, combined=None):
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(directory / f'{name}.{extension}', dpi=300, bbox_inches='tight')
    if combined is not None:
        combined.savefig(fig, bbox_inches='tight')
    save_individual_panels(fig, directory, name)
    plt.close(fig)


def _curves(ax, pair, metric, *, updates=False):
    case, numpy_history, torch_history = pair
    for name, frame in (('NumPy', numpy_history), ('PyTorch', torch_history)):
        x = frame.epoch * (int(np.ceil(242 / case.batch)) if updates else 1)
        if updates:
            x = x / 1000
        ax.plot(x, frame[metric], linewidth=1.5, **STYLES[name])
    ax.set_xlabel('Aktualizacje parametrów [tys.]' if updates else 'Epoka')
    ax.set_ylabel({'train_loss': 'Strata treningowa (BCE)', 'test_loss': 'Strata testowa (BCE)',
                   'f1': 'F1 na teście'}[metric])
    if metric == 'f1':
        ax.set_ylim(-.025, 1.025)
    else:
        ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)


def _paired_points(ax, rows, metric):
    if rows.empty:
        _empty(ax)
        return
    positions = np.arange(len(rows))
    for i, row in enumerate(rows.itertuples()):
        ax.plot([getattr(row, f'numpy_{metric}'), getattr(row, f'torch_{metric}')],
                [i, i], color='#B6BDC5', linewidth=1)
    for name, prefix, offset, marker in (('NumPy', 'numpy', -.07, 'o'),
                                         ('PyTorch', 'torch', .07, 's')):
        ax.scatter(rows[f'{prefix}_{metric}'], positions + offset, s=35,
                   color=STYLES[name]['color'], marker=marker, zorder=3)
    ax.set_yticks(positions, rows.label)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xlabel({'f1': 'F1 na teście', 'recall': 'Recall klasy Disease'}[metric])


def main_figures(pairs, table, directory, combined=None):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.5))
    baseline = next((p for p in pairs if p[0].key == Case('', '').key), None)
    for ax, metric in zip(axes, ('train_loss', 'test_loss', 'f1')):
        if baseline is None:
            _empty(ax)
        else:
            _curves(ax, baseline, metric)
    _finish(fig, '1. Bazowa sieć [25] - przebieg uczenia (10 000 epok)')
    _save(fig, directory, '01_baseline', combined)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for row_axes, group in zip(axes, ('width', 'normalization')):
        for ax, metric in zip(row_axes, ('f1', 'recall')):
            _paired_points(ax, table.loc[table.group == group], metric)
            ax.set_title(TITLES[group], fontsize=10)
    _finish(fig, '2. Wpływ szerokości i standaryzacji (10 000 epok)', markers=('o', 's'))
    _save(fig, directory, '02_width_normalization', combined)

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.5))
    for row_axes, group in zip(axes, ('depth', 'depth_30000')):
        rows = table.loc[table.group == group]
        for ax, metric in zip(row_axes, ('train_loss', 'f1')):
            if rows.empty:
                _empty(ax)
            else:
                depths = [len(json.loads(value)) for value in rows.hidden_widths]
                for name, prefix in (('NumPy', 'numpy'), ('PyTorch', 'torch')):
                    # Scatter avoids implying measurements at missing depths.
                    ax.scatter(depths, rows[f'{prefix}_{metric}'],
                               marker='o' if name == 'NumPy' else 'x', s=35,
                               color=STYLES[name]['color'], zorder=3)
                ax.set_xticks([1, 2, 3, 4, 5, 10])
                ax.set_xlabel('Liczba warstw ukrytych (po 25 neuronów)')
                ax.set_ylabel('Strata treningowa (BCE)' if metric == 'train_loss' else 'F1 na teście')
                ax.set_ylim(bottom=0)
                if metric == 'f1':
                    ax.set_ylim(-.025, 1.025)
            ax.set_title(TITLES[group], fontsize=10)
    _finish(fig, '3. Wpływ głębokości i budżetu treningu', markers=('o', 'x'))
    _save(fig, directory, '03_depth', combined)

    fig, axes = plt.subplots(3, 1, figsize=(8, 10))
    selections = [('Batchowanie', ['batching']),
                  ('Inicjalizacja warstw ukrytych', ['initialization']),
                  ('Optymalizator i głębokość', ['optimizer', 'optimizer_depth_2', 'optimizer_depth_3'])]
    for ax, (title, groups) in zip(axes, selections):
        rows = table.loc[table.group.isin(groups)]
        if rows.empty:
            _empty(ax)
        else:
            positions = np.arange(len(rows))
            ax.axvline(0, color='#333333', linewidth=1)
            ax.hlines(positions, 0, rows.delta_f1_pp, color='#8B949E', linewidth=2)
            ax.scatter(rows.delta_f1_pp, positions, color='#4B5563', s=35, zorder=3)
            limit = max(3, float(rows.delta_f1_pp.abs().max()) * 1.3)
            ax.set_xlim(-limit, limit)
            for i, delta in enumerate(rows.delta_f1_pp):
                ax.annotate(f'{delta:+.2f}', (delta, i), xytext=(5 if delta >= 0 else -5, 0),
                            textcoords='offset points', ha='left' if delta >= 0 else 'right',
                            va='center', fontsize=9)
            ax.set_yticks(positions, rows.label)
            ax.set_ylim(len(rows) - .6, -.6)
            ax.set_xlabel('Delta F1 [p.p.]: PyTorch - NumPy')
        ax.set_title(title, fontsize=11)
    _finish(fig, '4. Różnice wyników końcowych (10 000 epok)', legend=False)
    _save(fig, directory, '04_factors_delta', combined)


def appendix_figures(pairs, directory, combined=None):
    groups = list(dict.fromkeys(case.group for case in expected_cases()))
    for group in groups:
        selected = [pair for pair in pairs if pair[0].group == group]
        if not selected:
            continue
        variants = [(False, selected)]
        if group == 'batching':
            variants.append((True, selected))
        for updates, members in variants:
            for start in range(0, len(members), 3):
                chunk = members[start:start + 3]
                fig, axes = plt.subplots(len(chunk), 2, squeeze=False,
                                         figsize=(9, 2.65 * len(chunk) + .8))
                for row_axes, pair in zip(axes, chunk):
                    for ax, metric in zip(row_axes, ('train_loss', 'f1')):
                        _curves(ax, pair, metric, updates=updates)
                        ax.set_title(pair[0].label, fontsize=10)
                suffix = '_updates' if updates else ''
                _finish(fig, TITLES[group] + (' - według aktualizacji' if updates else ''))
                _save(fig, directory, f'{group}{suffix}_{start // 3 + 1:02d}', combined)




def main(torch_dir: str, numpy_dir: str = 'src/lista3/results',
         output_dir: str = 'src/lista4/results/comparison/report') -> None:
    """Export a comparison report from saved results; never run training."""
    torch_path, numpy_path, output_path = [Path(p).resolve() for p in (torch_dir, numpy_dir, output_dir)]
    for path in (torch_path, numpy_path):
        if not path.is_dir():
            raise ValueError(f'Katalog wejściowy nie istnieje: {path}')
    if (output_path.is_relative_to(torch_path) or output_path.is_relative_to(numpy_path)
            or torch_path.is_relative_to(output_path) or numpy_path.is_relative_to(output_path)):
        raise ValueError('Katalog raportu musi być oddzielony od katalogów wyników wejściowych')
    if output_path.exists() and any(output_path.iterdir()):
        raise ValueError('Katalog raportu nie jest pusty; wybierz nowy output_dir dla nowej migawki')
    started = datetime.now(timezone.utc).isoformat()
    pairs, table, coverage, manifest = match_results(torch_path, numpy_path)
    output_path.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path / 'comparison.csv', index=False)
    coverage.to_csv(output_path / 'coverage.csv', index=False)
    (output_path / 'sources.json').write_text(json.dumps({
        'started_utc': started, 'snapshot_completed_utc': datetime.now(timezone.utc).isoformat(),
        'torch_dir': str(torch_path), 'numpy_dir': str(numpy_path),
        'metadata_origin': 'historical_map', 'files': manifest,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .16, 'pdf.fonttype': 42}):
        with PdfPages(output_path / 'report.pdf', metadata={
            'Title': 'NumPy i PyTorch - porównanie wyników listy 3 i 4',
            'Subject': 'Figury główne i aneks; dane i źródła w plikach CSV i JSON',
        }) as combined:
            main_figures(pairs, table, output_path / 'figures', combined)
            appendix_figures(pairs, output_path / 'appendix', combined)
    print(f'Raport: {output_path}')
    print(f'Dopasowane pary: {len(table)}/{len(expected_cases())}; szczegóły: coverage.csv')


if __name__ == '__main__':
    import fire
    fire.Fire(main)
