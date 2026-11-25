"""Run the declared architecture comparisons on a shared train/validation split."""

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision

from lista4.baseline.run_baseline import NORMALIZATION
from lista5.data import training_loaders, training_split
from lista5.training import resolve_device, train_variant
from .baseline import import_baseline
from .config import validate_declarations
from .report import generate_report


ROOT = Path(__file__).resolve().parents[3]


def new_output(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=base)).resolve()


def run_architecture(variants, groups, config, *, data_dir=None, output_dir=None,
                     baseline_dir=None):
    if not variants:
        raise ValueError('Brak wariantów. Dodaj deklaracje w lista5.architecture.config.')
    validate_declarations(variants, groups)
    device = resolve_device(config.device)
    data_dir = Path(data_dir or ROOT / 'data/CIFAR10').resolve()
    train, validation, classes = training_split(data_dir, config.split_seed)
    output = new_output(output_dir or ROOT / 'src/lista5/results/architecture')
    metadata = {
        'training': asdict(config), 'device': str(device), 'classes': classes,
        'data_dir': str(data_dir), 'split_sizes': [len(train), len(validation)],
        'dataset': 'CIFAR-10', 'normalization': NORMALIZATION,
        'optimizer': 'Adam', 'weight_decay': 0.0, 'loss': 'CrossEntropyLoss',
        'versions': {'torch': str(torch.__version__), 'torchvision': torchvision.__version__,
                     'scikit-learn': sklearn.__version__},
    }
    baseline = import_baseline(ROOT, baseline_dir, metadata, config, output)
    print(f"MLP (lista 4): {baseline['status']}", flush=True)
    (output / 'config.json').write_text(json.dumps(
        dict(metadata, baseline=baseline,
             variants=[{'id': v.id, 'label': v.label} for v in variants]),
        ensure_ascii=False, indent=2) + '\n')
    np.savez(output / 'split_indices.npz', train=train.indices, validation=validation.indices)
    pd.DataFrame(
        [(group.id, group.factor, variant) for group in groups for variant in group.variants],
        columns=['group_id', 'factor', 'variant_id'],
    ).to_csv(output / 'groups.csv', index=False)

    rows = []
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
        for variant in variants:
            for seed in config.seeds:
                folder = output / 'runs' / variant.id / str(seed)
                folder.mkdir(parents=True)
                loaders = training_loaders(train, validation, config.batch_size, seed)
                result = train_variant(variant, seed, config, device, loaders, folder, metadata)
                rows.append(dict(variant_id=variant.id, label=variant.label, seed=seed, **result))
                pd.DataFrame(rows).to_csv(output / 'summary.csv', index=False)
    generate_report(output)
    return output
