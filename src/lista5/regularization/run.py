"""Train one regularization group and save its results."""

from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lista4.baseline.run_baseline import NORMALIZATION
from lista5.architecture.config import Variant
from lista5.architecture.run import ROOT, new_output
from lista5.data import training_loaders, training_split
from lista5.training import resolve_device, train_variant
from .config import ADAMW_SETTINGS, select_trials, validate_roles


def run_regularization(group, model_id, config, *, data_dir=None, output_dir=None, trial_id=None):
    base, trials = select_trials(group, model_id)
    if trial_id is not None:
        matching = tuple(trial for trial in trials if trial.id == trial_id)
        if not matching:
            choices = ', '.join(trial.id for trial in trials)
            raise ValueError(f'Nieznany wariant {trial_id!r} w grupie {group}. Dostępne: {choices}.')
        trials = matching
    base_model = base.build()
    for trial in trials:
        validate_roles(base_model, trial.settings)

    device = resolve_device(config.device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    data_dir = Path(data_dir or ROOT / 'data/CIFAR10').resolve()
    train, validation, classes = training_split(data_dir, config.split_seed)
    output = new_output(output_dir or ROOT / 'src/lista5/results/regularization')
    metadata = {
        'group': group, 'model_id': base.id, 'base_architecture': repr(base_model),
        'training': asdict(config), 'device': str(device), 'classes': classes,
        'data_dir': str(data_dir), 'dataset': 'CIFAR-10',
        'preprocessing': {'normalization': NORMALIZATION, 'scale_to_unit_interval': True,
                          'augmentation': False},
        'optimizer': 'AdamW', 'optimizer_settings': ADAMW_SETTINGS,
        'loss': 'CrossEntropyLoss',
    }
    (output / 'config.json').write_text(json.dumps(
        dict(metadata, variants=[asdict(trial) for trial in trials]),
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    np.savez(output / 'split_indices.npz', train=train.indices, validation=validation.indices)

    rows = []
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
        for trial in trials:
            variant = Variant(trial.id, trial.label, partial(trial.settings.build_model, base.build))
            settings = asdict(trial.settings)
            for seed in config.seeds:
                folder = output / 'runs' / trial.id / str(seed)
                folder.mkdir(parents=True)
                loaders = training_loaders(train, validation, config.batch_size, seed)
                result = train_variant(
                    variant, seed, config, device, loaders, folder,
                    dict(metadata, regularization=settings),
                    optimizer_factory=trial.settings.build_optimizer,
                )
                rows.append(dict(variant_id=trial.id, label=trial.label, seed=seed,
                                 **settings, **result))
                pd.DataFrame(rows).to_csv(output / 'summary.csv', index=False)
    return output
