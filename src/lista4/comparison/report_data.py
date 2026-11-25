"""Read saved experiments once and match configurations without running training."""

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ('train_loss', 'test_loss', 'accuracy', 'f1', 'precision', 'recall')
HISTORY_COLUMNS = ('epoch', *METRICS)


@dataclass(frozen=True)
class Case:
    group: str
    name: str
    widths: tuple[int, ...] = (25,)
    normalized: bool = True
    epochs: int = 10000
    initialization: str = 'normal'
    hidden_std: float = 0.01
    output_std: float = 0.01
    optimizer: str = 'gd'
    batch: int = 242

    @property
    def label(self):
        labels = {
            'standardized': 'Ze standaryzacją', 'raw': 'Bez standaryzacji',
            'mlp_baseline': 'MLP [25]', 'logistic': 'Regresja logistyczna',
            'full_batch': 'Full-batch (242)', 'sgd': 'SGD (1)',
            'mini_batch_32': 'Mini-batch (32)', 'normal_std_0_01': 'Normalna: std=0.01',
            'normal_std_1': 'Normalna: std=1', 'normal_std_10': 'Normalna: std=10',
            'he': 'He', 'normal_std_1_output_0_01': 'Ukryta: 1, wyjście: 0.01',
            'normal_std_1_output_1': 'Ukryta: 1, wyjście: 1',
        }
        if self.name.startswith('width_'):
            return f'{self.widths[0]} neuronów'
        if self.name.startswith('depth_'):
            return f'{len(self.widths)} warstw'
        if '_depth_' in self.name:
            return f'{self.optimizer.upper()}, warstwy: {len(self.widths)}'
        return labels.get(self.name, self.name)

    @property
    def key(self):
        inputs = (25, *self.widths)
        stds = [math.sqrt(2 / inputs[i]) if self.initialization == 'he'
                else self.hidden_std for i in range(len(self.widths))]
        stds.append(self.output_std)
        return configuration_key(
            self.widths, self.normalized, self.epochs, self.initialization,
            stds, self.optimizer, self.batch,
        )


def configuration_key(widths, normalized, epochs, initialization, stds, optimizer,
                      batch, *, features=25, train_samples=242, test_samples=61,
                      seed=0, split_seed=42, learning_rate=0.01, initial_bias=0.0,
                      shuffle=None, beta1=0.9, beta2=0.999, epsilon=1e-8):
    """Include actual layer stds, data split and Adam settings in the match."""
    return (tuple(widths), bool(normalized), int(epochs), initialization,
            tuple(round(float(std), 12) for std in stds), optimizer, int(batch),
            int(features), int(train_samples), int(test_samples), int(seed), int(split_seed),
            float(learning_rate), float(initial_bias),
            batch < train_samples if shuffle is None else bool(shuffle),
            (float(beta1), float(beta2), float(epsilon)) if optimizer == 'adam' else None)


def expected_cases() -> list[Case]:
    """Historical map for legacy PyTorch CSVs: 25 features and 242/61 samples.

    This deliberately does not infer old settings from mutable training code.
    """
    base = Case('', '')
    cases = []
    for width in (6, 25, 100):
        cases.append(replace(base, group='width', name=f'width_{width}', widths=(width,)))
    for normalized, name in ((True, 'standardized'), (False, 'raw')):
        cases.append(replace(base, group='normalization', name=name, normalized=normalized))
    for epochs, group in ((10000, 'depth'), (30000, 'depth_30000')):
        for depth in (1, 2, 3, 4, 5, 10):
            cases.append(replace(base, group=group, name=f'depth_{depth}',
                                 widths=(25,) * depth, epochs=epochs))
    for normalized, group in ((True, 'models_normalized'), (False, 'models_raw')):
        for widths, name in (((25,), 'mlp_baseline'), ((), 'logistic')):
            cases.append(replace(base, group=group, name=name, widths=widths, normalized=normalized))
    for batch, name in ((242, 'full_batch'), (1, 'sgd'), (32, 'mini_batch_32')):
        cases.append(replace(base, group='batching', name=name, batch=batch))
    for name, std, method in (('normal_std_0_01', .01, 'normal'),
                              ('normal_std_1', 1., 'normal'),
                              ('normal_std_10', 10., 'normal'), ('he', .01, 'he')):
        cases.append(replace(base, group='initialization', name=name,
                             hidden_std=std, initialization=method))
    for depth, group in ((1, 'optimizer'), (2, 'optimizer_depth_2'), (3, 'optimizer_depth_3')):
        for optimizer in ('gd', 'adam'):
            cases.append(replace(base, group=group, name=f'{optimizer}_depth_{depth}',
                                 widths=(25,) * depth, optimizer=optimizer))
    for std, name in ((.01, 'normal_std_1_output_0_01'), (1., 'normal_std_1_output_1')):
        cases.append(replace(base, group='initialization_output', name=name,
                             hidden_std=1., output_std=std))
    return cases


def read_snapshot(torch_dir: Path, numpy_dir: Path):
    """List files first, then retain their bytes; all later work uses this copy."""
    paths = set(torch_dir.rglob('*.csv'))
    for path in numpy_dir.rglob('*.csv'):
        relative = path.relative_to(numpy_dir)
        if not {'runs', 'groups'}.intersection(relative.parts) and path.name in {'summary.csv', 'history.csv'}:
            paths.add(path)
    snapshot, manifest = {}, []
    for path in sorted(paths):
        try:
            content = path.read_bytes()
            snapshot[path] = content
            manifest.append({'path': str(path), 'sha256': sha256(content).hexdigest(), 'bytes': len(content)})
        except OSError as error:
            manifest.append({'path': str(path), 'error': str(error)})
    return snapshot, manifest


def read_csv(snapshot, path):
    if path not in snapshot:
        raise ValueError(f'Brak pliku w migawce: {path}')
    try:
        return pd.read_csv(BytesIO(snapshot[path]))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as error:
        raise ValueError(f'Niepoprawny CSV: {path}: {error}') from error


def validate_history(frame):
    missing = set(HISTORY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f'Brak kolumn: {sorted(missing)}')
    if frame.empty:
        raise ValueError('Pusta historia')
    frame = frame.copy()
    for column in HISTORY_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f'Niekompletna lub nieskończona wartość: {column}')
    epochs = frame.epoch.to_numpy(dtype=float)
    if epochs[0] != 0 or (epochs != np.floor(epochs)).any() or (np.diff(epochs) <= 0).any():
        raise ValueError('Epoki muszą zaczynać się od 0 i ściśle rosnąć jako liczby całkowite')
    for column in ('accuracy', 'f1', 'precision', 'recall'):
        if not frame[column].between(0, 1).all():
            raise ValueError(f'Metryka poza zakresem [0,1]: {column}')
    if (frame[['train_loss', 'test_loss']] < 0).any().any():
        raise ValueError('Ujemna strata')
    return frame


def _boolean(value):
    if str(value).lower() not in ('true', 'false', '1', '0'):
        raise ValueError(f'Niepoprawna wartość logiczna: {value}')
    return str(value).lower() in ('true', '1')


def numpy_key(row):
    widths = tuple(json.loads(row['hidden_widths']))
    method = row.get('initialization', 'normal')
    if 'layer_initialization_stds' in row:
        stds = json.loads(row['layer_initialization_stds'])
    else:
        stds = [float(row['initialization_std'])] * (len(widths) + 1)
    if len(stds) != len(widths) + 1:
        raise ValueError('Liczba odchyleń inicjalizacji nie pasuje do architektury')
    batch, train_samples = int(row['batch_size']), int(row['train_samples'])
    return configuration_key(
        widths, _boolean(row['normalized']), row['requested_epochs'], method, stds,
        row.get('optimizer', 'gd'), batch, features=row['feature_count'],
        train_samples=train_samples, test_samples=row['test_samples'], seed=row['seed'],
        split_seed=row['split_seed'], learning_rate=row['learning_rate'],
        initial_bias=row['initial_bias'],
        shuffle=_boolean(row['shuffle']) if 'shuffle' in row else batch < train_samples,
        beta1=row.get('beta1', .9), beta2=row.get('beta2', .999), epsilon=row.get('epsilon', 1e-8),
    )


def match_results(torch_dir: Path, numpy_dir: Path):
    """Return matched histories, final table, coverage and source fingerprints."""
    snapshot, manifest = read_snapshot(torch_dir, numpy_dir)
    index, coverage = {}, []
    for source in manifest:
        if 'error' in source:
            coverage.append({'group': '__source__', 'name': source['path'],
                             'status': 'unreadable_source', 'detail': source['error']})
    summary_paths = [p for p in snapshot if p.name == 'summary.csv' and p.is_relative_to(numpy_dir)]
    # Sort by the timestamped run directory, including test_case2 subdirectories.
    for path in sorted(summary_paths, key=lambda p: (p.parent.name, str(p))):
        try:
            summary = read_csv(snapshot, path)
            histories = read_csv(snapshot, path.with_name('history.csv'))
            for row in summary.to_dict('records'):
                try:
                    if row['status'] != 'completed' or row['completed_epochs'] != row['requested_epochs']:
                        continue
                    frame = histories.loc[histories.run_id == row['run_id']].rename(columns={
                        'training_loss': 'train_loss', 'evaluation_loss': 'test_loss',
                    })
                    frame = validate_history(frame)
                    if frame.epoch.iloc[-1] != row['requested_epochs']:
                        raise ValueError('Historia nie osiąga deklarowanego budżetu epok')
                    key = numpy_key(row)
                    index[key] = (path, row['run_id'], frame)
                except (ValueError, KeyError, TypeError) as error:
                    coverage.append({'group': '__numpy_source__', 'name': row.get('run_id', ''),
                                     'status': 'invalid_numpy', 'detail': str(error), 'numpy_source': str(path)})
        except (ValueError, KeyError, AttributeError) as error:
            coverage.append({'group': '__numpy_source__', 'name': '', 'status': 'invalid_numpy',
                             'detail': str(error), 'numpy_source': str(path)})

    pairs, finals = [], []
    cases = expected_cases()
    known_paths = {torch_dir / case.group / f'{case.name}.csv' for case in cases}
    for path in snapshot:
        if path.is_relative_to(torch_dir) and path not in known_paths:
            coverage.append({'group': '__torch_source__', 'name': path.name, 'status': 'unknown_torch',
                             'detail': 'Brak historycznej mapy konfiguracji', 'torch_source': str(path)})
    for case in cases:
        path = torch_dir / case.group / f'{case.name}.csv'
        match = index.get(case.key)
        entry = {'group': case.group, 'name': case.name, 'requested_epochs': case.epochs,
                 'torch_source': str(path), 'numpy_source': str(match[0]) if match else '',
                 'numpy_run_id': match[1] if match else '', 'metadata_origin': 'historical_map',
                 'status': 'matched', 'detail': ''}
        if path not in snapshot:
            entry.update(status='missing_torch', detail='Brak pliku w migawce')
        else:
            try:
                torch_history = validate_history(read_csv(snapshot, path))
                last_epoch = int(torch_history.epoch.iloc[-1])
                entry['observed_epochs'] = last_epoch
                if last_epoch < case.epochs:
                    entry.update(status='incomplete_torch', detail=f'{last_epoch}/{case.epochs} epok')
                elif last_epoch > case.epochs:
                    entry.update(status='invalid_torch', detail='Historia przekracza oczekiwany budżet epok')
                elif match is None:
                    entry.update(status='missing_numpy', detail='Brak ukończonego przebiegu o zgodnych ustawieniach')
                else:
                    numpy_path, run_id, numpy_history = match
                    pairs.append((case, numpy_history, torch_history))
                    final = {
                        **entry, 'label': case.label, 'hidden_widths': json.dumps(case.widths),
                        'normalized': case.normalized, 'initialization': case.initialization,
                        'hidden_std': case.hidden_std, 'output_std': case.output_std,
                        'layer_initialization_stds': json.dumps(case.key[4]),
                        'optimizer': case.optimizer, 'batch_size': case.batch,
                        'beta1': .9 if case.optimizer == 'adam' else None,
                        'beta2': .999 if case.optimizer == 'adam' else None,
                        'epsilon': 1e-8 if case.optimizer == 'adam' else None,
                        'feature_count': 25, 'train_samples': 242, 'test_samples': 61,
                        'model_seed': 0, 'split_seed': 42, 'learning_rate': .01,
                        'torch_sha256': sha256(snapshot[path]).hexdigest(),
                        'numpy_summary_sha256': sha256(snapshot[numpy_path]).hexdigest(),
                        'numpy_history_sha256': sha256(snapshot[numpy_path.with_name('history.csv')]).hexdigest(),
                    }
                    for metric in METRICS:
                        final[f'numpy_{metric}'] = float(numpy_history[metric].iloc[-1])
                        final[f'torch_{metric}'] = float(torch_history[metric].iloc[-1])
                    final['delta_f1_pp'] = 100 * (final['torch_f1'] - final['numpy_f1'])
                    finals.append(final)
            except (ValueError, KeyError, TypeError) as error:
                entry.update(status='invalid_torch', detail=str(error))
        coverage.append(entry)
    comparison = pd.DataFrame(finals)
    if comparison.empty:
        comparison = pd.DataFrame(columns=['group', 'name', 'label', 'requested_epochs',
                                           *[f'{prefix}_{m}' for prefix in ('numpy', 'torch') for m in METRICS],
                                           'delta_f1_pp'])
    return pairs, comparison, pd.DataFrame(coverage), manifest
