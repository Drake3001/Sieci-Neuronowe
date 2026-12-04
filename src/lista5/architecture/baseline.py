"""Import the existing CIFAR-10 MLP history for validation comparisons."""

from pathlib import Path

import pandas as pd
import torch

from lista4.baseline.run_baseline import NORMALIZATION, build_model
from lista5.training import HISTORY_COLUMNS, summarize


def import_baseline(root, directory, metadata, config, output):
    explicit = directory is not None
    if explicit:
        directory = Path(directory).resolve()
    else:
        candidates = sorted((root / 'src/lista4/results/baseline').glob('*/best_model.pt'),
                            reverse=True)
        directory = next((p.parent for p in candidates
                          if (p.parent / 'history.csv').is_file()
                          and (p.parent / 'metrics.csv').is_file()), None)
        if directory is None:
            return {'status': 'missing', 'detail': 'No saved lista4 baseline found'}

    try:
        checkpoint = torch.load(directory / 'best_model.pt', map_location='cpu', weights_only=True)
        history = pd.read_csv(directory / 'history.csv').rename(columns={
            'train_f1_score_avg': 'train_f1', 'validation_f1_score_avg': 'validation_f1',
        })
        settings = checkpoint['config']
        required = ['train_loss', 'validation_loss', 'train_accuracy', 'validation_accuracy']
        if (history['epoch'].tolist() != list(range(settings['epochs'] + 1))
                or not history[required].notna().all().all()
                or checkpoint['epoch'] != history['validation_loss'].idxmin()):
            raise ValueError('Incomplete history or inconsistent best epoch')
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        if explicit:
            raise ValueError(f'Cannot import baseline from {directory}: {exc}') from exc
        return {'status': 'invalid', 'source': str(directory), 'detail': str(exc)}

    expected = {
        'epochs': config.epochs, 'batch_size': config.batch_size,
        'learning_rate': config.learning_rate, 'seed': config.split_seed,
        'device': metadata['device'], 'optimizer': 'Adam',
        'validation_fraction': 0.1, 'normalization': NORMALIZATION,
        'scale_to_unit_interval': True,
    }
    differences = {key: {'baseline': settings.get(key), 'cnn': value}
                   for key, value in expected.items()
                   if settings.get(key) != value}
    if settings['seed'] not in config.seeds:
        differences['model_seed'] = {'baseline': settings['seed'], 'cnn': list(config.seeds)}
    if metadata['split_sizes'] != [45000, 5000]:
        differences['split_sizes'] = {'baseline': [45000, 5000], 'cnn': metadata['split_sizes']}
    if checkpoint['classes'] != metadata['classes']:
        differences['classes'] = {'baseline': checkpoint['classes'], 'cnn': metadata['classes']}

    history = history.reindex(columns=HISTORY_COLUMNS)
    history.to_csv(output / 'baseline_history.csv', index=False)
    best = history.iloc[checkpoint['epoch']].dropna()
    last = history.iloc[-1].dropna()
    with torch.random.fork_rng(devices=[]):
        parameter_count = sum(p.numel() for p in build_model().parameters())
    pd.DataFrame([dict(label='MLP (lista 4)', seed=settings['seed'],
                       parameter_count=parameter_count, **summarize(best, last))]).to_csv(
                           output / 'baseline_summary.csv', index=False)
    return {'status': 'different_conditions' if differences else 'comparable',
            'source': str(directory), 'differences': differences}
