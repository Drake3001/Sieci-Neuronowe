"""Continue the selected Dropout run from saved weights with fresh optimizer state."""

from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lista4.baseline.run_baseline import NORMALIZATION
from lista5.architecture.config import TrainingConfig, Variant
from lista5.architecture.report import plot_history
from lista5.architecture.run import ROOT, new_output
from lista5.data import training_loaders, training_split
from lista5.training import HISTORY_COLUMNS, build_model, resolve_device, train_variant
from .config import ADAMW_SETTINGS, select_trials


def read_source(path):
    if (path.name != 'last_model.pt' or path.parent.parent.name != 'dropout_050'
            or path.parent.parent.parent.name != 'runs'):
        raise ValueError('Wskaż plik runs/dropout_050/SEED/last_model.pt z przebiegu Dropout')
    run_dir = path.parents[3]
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    base, trials = select_trials('dropout', 'cnn_baseline')
    trial = next(trial for trial in trials if trial.id == 'dropout_050')
    settings = asdict(trial.settings)
    expected = {
        'group': 'dropout', 'model_id': base.id, 'dataset': 'CIFAR-10',
        'optimizer': 'AdamW', 'optimizer_settings': ADAMW_SETTINGS,
        'loss': 'CrossEntropyLoss',
        'preprocessing': {'normalization': NORMALIZATION, 'scale_to_unit_interval': True,
                          'augmentation': False},
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value or config.get(key) != json.loads(json.dumps(value)):
            raise ValueError(f'Niezgodne ustawienie źródłowe: {key}')

    seed, epoch = checkpoint['seed'], checkpoint['epoch']
    original = checkpoint['training']
    if (checkpoint['variant_id'] != trial.id or checkpoint['regularization'] != settings
            or str(seed) != path.parent.name or seed not in original['seeds']
            or type(epoch) is not int or epoch < 1 or epoch != original['epochs']
            or config['training'] != json.loads(json.dumps(original))
            or any(checkpoint[key] != config[key] for key in ('data_dir', 'classes', 'device'))):
        raise ValueError('Checkpoint nie odpowiada końcowi zapisanego przebiegu Dropout 0.50')

    history = pd.read_csv(path.parent / 'history.csv', float_precision='round_trip')
    if (not set(HISTORY_COLUMNS) <= set(history.columns)
            or history['epoch'].tolist() != list(range(epoch + 1))
            or not np.isfinite(history.loc[:, list(HISTORY_COLUMNS[2:])]).all().all()
            or not math.isclose(history.iloc[-1]['validation_loss'], checkpoint['validation_loss'],
                                rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError('Historia źródłowa nie odpowiada checkpointowi')
    return run_dir, checkpoint, history, base, trial


def extend_dropout(checkpoint_path, *, additional_epochs=20, output_dir=None):
    if type(additional_epochs) is not int or additional_epochs < 1:
        raise ValueError('additional_epochs musi być dodatnią liczbą całkowitą')
    path = Path(checkpoint_path).resolve()
    source, checkpoint, original_history, base, trial = read_source(path)
    seed, start_epoch = checkpoint['seed'], checkpoint['epoch']
    device = resolve_device(checkpoint['device'])
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    config = TrainingConfig(**dict(checkpoint['training'], seeds=(seed,),
                                   epochs=start_epoch + additional_epochs, device=str(device)))
    variant = Variant(trial.id, trial.label, partial(trial.settings.build_model, base.build))
    model = build_model(variant.build, seed, device)
    if repr(model) != checkpoint['architecture']:
        raise ValueError('Architektura Dropout nie odpowiada zapisanemu modelowi')
    model.load_state_dict(checkpoint['state_dict'])
    train, validation, classes = training_split(checkpoint['data_dir'], config.split_seed)
    with np.load(source / 'split_indices.npz') as indices:
        if (classes != checkpoint['classes']
                or not np.array_equal(indices['train'], train.indices)
                or not np.array_equal(indices['validation'], validation.indices)):
            raise ValueError('Podział CIFAR-10 nie odpowiada zapisanemu przebiegowi')

    output = new_output(output_dir or ROOT / 'src/lista5/results/regularization_extensions')
    metadata = {key: value for key, value in checkpoint.items()
                if key not in ('state_dict', 'epoch', 'validation_loss')}
    metadata.update(training=asdict(config), device=str(device),
                    extension={'source_checkpoint': str(path),
                               'start_epoch': start_epoch, 'additional_epochs': additional_epochs,
                               'optimizer_restarted': True, 'random_generators_reseeded': True})
    (output / 'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf-8')
    np.savez(output / 'split_indices.npz', train=train.indices, validation=validation.indices)

    loaders = training_loaders(train, validation, config.batch_size, seed)
    torch.manual_seed(seed)
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
        result = train_variant(
            variant, seed, config, device, loaders, output, metadata,
            optimizer_factory=trial.settings.build_optimizer,
            starting_model=model, start_epoch=start_epoch,
        )
    segment = pd.read_csv(output / 'history.csv', float_precision='round_trip')
    combined = (original_history if segment.empty
                else pd.concat([original_history, segment], ignore_index=True))
    combined.to_csv(output / 'history.csv', index=False)

    comparison = [('przed_restartem', original_history.iloc[-1])]
    if not segment.empty:
        comparison.extend([
            ('najlepsza_epoka_dogrywki', segment.loc[segment['validation_loss'].idxmin()]),
            ('ostatnia_zapisana_epoka', segment.iloc[-1]),
        ])
    reference_loss = original_history['validation_loss'].min()
    pd.DataFrame([
        {'point': point, 'status': result['status'], 'error': result['error'],
         **row.to_dict(), 'delta_validation_loss_vs_previous_min': row['validation_loss'] - reference_loss}
        for point, row in comparison
    ]).to_csv(output / 'summary.csv', index=False)
    plot_history([(trial.label, combined, '-')], 'Dogrywka Dropout p=0,50', output / 'plots',
                 restart_epoch=start_epoch)
    if result['status'] != 'completed':
        raise RuntimeError(f"Dogrywka nieukończona ({result['error']}). Wyniki częściowe: {output}")
    return output
