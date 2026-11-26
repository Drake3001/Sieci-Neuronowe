"""Compare completed transfer runs using their saved experiment artifacts."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lista5.architecture.report import plot_history
from lista5.architecture.run import new_output


GROUPS = {
    'strategia': ('A', 'B', 'C'),
    'rozdzielczosc': ('B', 'D'),
    'architektura': ('B', 'E'),
}
VALIDATION_METRICS = ('validation_f1', 'validation_accuracy', 'validation_loss')
HISTORY_METRICS = (*VALIDATION_METRICS, 'train_f1', 'train_accuracy', 'train_loss')


def read_json(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Oczekiwano obiektu JSON w {path}')
    return value


def load_run(path):
    marker = path / 'run_summary.json'
    if not marker.is_file():
        raise ValueError(f'Brak potwierdzenia ukończenia przebiegu w {path}')
    summary = read_json(marker)
    metadata = read_json(path / 'config.json')
    training = metadata['training']
    history = pd.read_csv(path / 'history.csv', float_precision='round_trip')
    epochs = training['epochs']
    if epochs < 1 or summary['epochs'] != epochs or history['epoch'].tolist() != list(
            range(1, epochs + 1)):
        raise ValueError(f'Niekompletna historia epok w {path}')
    if not np.isfinite(history[list(HISTORY_METRICS)].to_numpy(dtype=float)).all():
        raise ValueError(f'Nieprawidłowe metryki w {path}')
    best = history.loc[history['validation_loss'].idxmin()]
    checkpoint = path / summary['checkpoint']
    if summary['best_epoch'] != best['epoch'] or not checkpoint.is_file():
        raise ValueError(f'Brak checkpointu lub niezgodna najlepsza epoka w {path}')
    elapsed = summary['elapsed_seconds']
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f'Nieprawidłowy czas przebiegu w {path}')
    with np.load(path / 'split_indices.npz') as indices:
        split = (indices['train'], indices['validation'])
    if [len(indices) for indices in split] != metadata['split_sizes']:
        raise ValueError(f'Niezgodny rozmiar podziału danych w {path}')
    return history, split, {
        'model': training['model'], 'image_size': training['image_size'], 'seed': training['seed'],
        'frozen_epochs': training['frozen_epochs'], 'best_epoch': int(best['epoch']),
        **{metric: float(best[metric]) for metric in VALIDATION_METRICS},
        'elapsed_seconds': elapsed, 'run_dir': str(path), 'checkpoint': str(checkpoint),
    }


def compare_runs(manifest_path, *, variants=None, output_dir=None):
    manifest = Path(manifest_path).resolve()
    runs = read_json(manifest)
    groups = GROUPS
    if variants is not None:
        selected = variants.split(',') if isinstance(variants, str) else variants
        if not isinstance(selected, (tuple, list)) or not all(
                isinstance(variant, str) for variant in selected):
            raise ValueError('Podaj warianty jako listę, np. --variants=B,D')
        selected = tuple(variant.strip() for variant in selected)
        if len(set(selected)) < 2 or len(set(selected)) != len(selected):
            raise ValueError('Wskaż co najmniej dwa różne warianty')
        groups = {'wybrane': selected}
    selected = tuple(dict.fromkeys(variant for group in groups.values() for variant in group))

    histories = {}
    rows = []
    reference = None
    for variant in selected:
        directory = runs.get(variant)
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError(f'Wskaż katalog przebiegu wariantu {variant} w {manifest}')
        path = (manifest.parent / directory).resolve()
        history, split, row = load_run(path)
        if reference is None:
            reference = split
        elif any(not np.array_equal(left, right)
                 for left, right in zip(reference, split, strict=True)):
            raise ValueError(f'Podział danych wariantu {variant} różni się od {selected[0]}')
        histories[variant] = history
        rows.append(dict(variant=variant, **row))

    output = new_output(output_dir or manifest.parent / 'comparison')
    summary = pd.DataFrame(rows).sort_values(
        [*VALIDATION_METRICS, 'variant'], ascending=[False, False, True, True])
    summary.to_csv(output / 'summary.csv', index=False)
    winner = summary.iloc[0].to_dict()
    (output / 'winner.json').write_text(json.dumps(winner, indent=2) + '\n', encoding='utf-8')
    for name, group in groups.items():
        target = output / name
        series = [(variant, histories[variant], '-') for variant in group]
        plot_history(series, name.capitalize(), target)
        summary.loc[summary['variant'].isin(group)].to_csv(target / 'summary.csv', index=False)
    return output, winner
