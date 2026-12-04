"""Compare completed regularization runs with a paired CNN baseline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lista5.architecture.report import plot_history
from lista5.architecture.run import ROOT, new_output


METRICS = ('loss', 'accuracy', 'f1')
HISTORY_METRICS = [f'{split}_{metric}' for split in ('train', 'validation') for metric in METRICS]
MATCH_FIELDS = ('model_id', 'base_architecture', 'device', 'dataset', 'classes',
                'preprocessing', 'optimizer', 'optimizer_settings', 'loss')
MATCH_TRAINING = ('epochs', 'batch_size', 'learning_rate', 'seeds', 'split_seed')


def load_source(directory, expected_group):
    directory = Path(directory).resolve()
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    if config.get('group') != expected_group or config.get('optimizer') != 'AdamW':
        raise ValueError(f'{directory}: oczekiwano grupy regularyzacji {expected_group} z AdamW')
    with np.load(directory / 'split_indices.npz') as data:
        indices = (data['train'], data['validation'])
    summary_path = directory / 'summary.csv'
    rows = {}
    if summary_path.is_file():
        summary = pd.read_csv(summary_path, dtype={'variant_id': str, 'seed': str},
                              keep_default_na=False)
        rows = {(row.variant_id, row.seed): row for row in summary.itertuples(index=False)}
    return directory, config, indices, rows


def require_compatible(reference, source):
    _, baseline, baseline_indices, _ = reference
    directory, config, indices, _ = source
    differences = [key for key in MATCH_FIELDS if baseline[key] != config[key]]
    for key in MATCH_TRAINING:
        expected, actual = baseline['training'][key], config['training'][key]
        if key == 'seeds':
            expected, actual = sorted(expected), sorted(actual)
        if expected != actual:
            differences.append(f'training.{key}')
    if not all(np.array_equal(a, b) for a, b in zip(baseline_indices, indices, strict=True)):
        differences.append('split_indices')
    if differences:
        raise ValueError(f'{directory}: niezgodne z baseline: {", ".join(differences)}')


def read_trial(directory, row, variant_id, seed, epochs):
    path = directory / 'runs' / variant_id / str(seed) / 'history.csv'
    if row is None and not path.is_file():
        return None, 'missing', 'Brak wyników przebiegu'
    try:
        history = pd.read_csv(path)
        if history.empty or not np.isfinite(history[['epoch', *HISTORY_METRICS]]).all().all():
            status = row.status if row is not None and row.status == 'failed' else 'incomplete'
            detail = row.error if status == 'failed' else 'Brak pełnych, skończonych metryk'
            return None, status, detail
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return None, 'incomplete', str(exc)
    if row is None:
        return history, 'incomplete', 'Brak wpisu w summary.csv'
    if row.status != 'completed':
        return history, row.status, row.error
    if history['epoch'].tolist() != list(range(epochs + 1)):
        return history, 'incomplete', 'Niepełna historia epok'
    return history, 'completed', ''


def comparison_values(history):
    best = history.loc[history['validation_loss'].idxmin()]
    last = history.iloc[-1]
    result = {f'best_validation_{metric}': best[f'validation_{metric}'] for metric in METRICS}
    result.update(best_epoch=int(best['epoch']),
                  validation_loss_rise=last['validation_loss'] - best['validation_loss'],
                  last_loss_gap=last['validation_loss'] - last['train_loss'],
                  last_accuracy_gap=last['train_accuracy'] - last['validation_accuracy'],
                  last_f1_gap=last['train_f1'] - last['validation_f1'])
    return result


def generate_report(baseline_dir, *, dropout_dir=None, weight_decay_dir=None,
                    batch_norm_dir=None, output_dir=None):
    supplied = {'dropout': dropout_dir, 'weight_decay': weight_decay_dir,
                'batch_norm': batch_norm_dir}
    if not any(supplied.values()):
        raise ValueError('Wskaż katalog co najmniej jednej grupy regularyzacji')
    reference = load_source(baseline_dir, 'baseline')
    sources = {group: load_source(directory, group)
               for group, directory in supplied.items() if directory}
    for source in sources.values():
        require_compatible(reference, source)

    base_dir, base_config, _, base_rows = reference
    epochs = base_config['training']['epochs']
    seeds = base_config['training']['seeds']
    coverage, comparisons, plots = [], [], {}
    references = {}
    for seed in seeds:
        label = 'Baseline CNN'
        history, status, detail = read_trial(
            base_dir, base_rows.get(('baseline', str(seed))), 'baseline', seed, epochs)
        coverage.append(dict(group='baseline', variant_id='baseline', seed=seed,
                             status=status, detail=detail))
        references[seed] = history, status, label

    for group, (directory, config, _, rows) in sources.items():
        for seed in seeds:
            baseline, baseline_status, label = references[seed]
            series = []
            if baseline is not None:
                title = label if baseline_status == 'completed' else f'{label} ({baseline_status})'
                series.append((title, baseline, '--'))
            for trial in config['variants']:
                variant_id = trial['id']
                history, status, detail = read_trial(
                    directory, rows.get((variant_id, str(seed))), variant_id, seed, epochs)
                entry = dict(group=group, variant_id=variant_id, seed=seed)
                coverage.append(dict(entry, status=status, detail=detail))
                if history is not None:
                    title = trial['label'] if status == 'completed' else f"{trial['label']} ({status})"
                    series.append((title, history, '-'))
                if status == baseline_status == 'completed':
                    base_values = comparison_values(baseline)
                    values = comparison_values(history)
                    comparisons.append(dict(
                        entry, label=trial['label'],
                        settings=json.dumps(trial['settings'], ensure_ascii=False),
                        **values,
                        **{f'baseline_{key}': val for key, val in base_values.items()},
                        **{f'delta_{key}': values[key] - val for key, val in base_values.items()
                           if key != 'best_epoch'},
                    ))
            if series:
                plots[group, seed] = series

    output = new_output(output_dir or ROOT / 'src/lista5/results/regularization_reports')
    pd.DataFrame(coverage).to_csv(output / 'coverage.csv', index=False)
    value_keys = (
        *(f'best_validation_{metric}' for metric in METRICS), 'best_epoch',
        'validation_loss_rise', 'last_loss_gap', 'last_accuracy_gap', 'last_f1_gap',
    )
    columns = ('group', 'variant_id', 'seed', 'label', 'settings', *value_keys,
               *(f'baseline_{key}' for key in value_keys),
               *(f'delta_{key}' for key in value_keys if key != 'best_epoch'))
    pd.DataFrame(comparisons, columns=columns).to_csv(output / 'comparison.csv', index=False)
    (output / 'sources.json').write_text(json.dumps(
        {'baseline': str(base_dir), **{group: str(source[0]) for group, source in sources.items()}},
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for (group, seed), series in plots.items():
        plot_history(series, f'{group} — seed {seed}', output / group / str(seed))
    return output
