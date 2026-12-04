"""Run and evaluate an explicitly configured CIFAR-10 transfer experiment."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision.datasets import CIFAR10

from lista4.baseline.run_baseline import split_training_data
from lista4.shared import evaluate, train_one_epoch
from lista4.shared.evaluate import evaluate_with_predictions
from lista5.architecture.run import new_output
from lista5.training import resolve_device
from .assets import DATA_DIR, ROOT, WEIGHTS, WEIGHTS_DIR, local_weight
from .models import (
    IMAGE_SIZES, IMAGENET_MEAN, IMAGENET_STD, RESIZE_ANTIALIAS, RESIZE_INTERPOLATION,
    build_classifier, image_transform,
)


RESULTS_DIR = ROOT / 'src/lista5/results/transfer'
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class TransferConfig:
    model: str
    image_size: int
    epochs: int
    batch_size: int
    seed: int
    split_seed: int
    frozen_epochs: int
    head_lr: float
    extractor_lr: float | None = None
    head_hidden_size: int | None = None
    train_per_class: int | None = None
    validation_per_class: int | None = None

    def __post_init__(self):
        if not isinstance(self.model, str) or self.model not in WEIGHTS:
            raise ValueError(f'model musi należeć do: {", ".join(WEIGHTS)}')
        if type(self.image_size) is not int or self.image_size not in IMAGE_SIZES:
            raise ValueError('image_size musi mieć wartość 32 lub 224')
        for name, minimum in (('epochs', 1), ('batch_size', 2), ('seed', 0),
                              ('split_seed', 0), ('frozen_epochs', 0)):
            self._validate_integer(name, minimum)
        for name in ('head_hidden_size', 'train_per_class', 'validation_per_class'):
            if getattr(self, name) is not None:
                self._validate_integer(name, 1)
        if self.seed >= 2**64 or self.split_seed >= 2**32:
            raise ValueError('seed musi być mniejszy od 2**64, a split_seed od 2**32')
        if self.frozen_epochs > self.epochs:
            raise ValueError('frozen_epochs nie może przekraczać epochs')
        self._validate_lr('head_lr')
        if self.extractor_lr is not None or self.frozen_epochs < self.epochs:
            self._validate_lr('extractor_lr')

    def _validate_integer(self, name, minimum):
        value = getattr(self, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} musi być liczbą całkowitą >= {minimum}')

    def _validate_lr(self, name):
        value = getattr(self, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} musi być dodatnią, skończoną liczbą')


def read_config(path):
    values = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(values, dict):
        raise ValueError('Konfiguracja musi być obiektem JSON')
    try:
        return TransferConfig(**values)
    except TypeError as exc:
        raise ValueError(f'Nieprawidłowe pola konfiguracji: {exc}') from exc


def load_cifar(data_dir, *, train, image_size):
    try:
        return CIFAR10(data_dir, train=train, download=False, transform=image_transform(image_size))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f'Nie można otworzyć CIFAR-10 w {data_dir}. Uruchom '
                         f'uv run lista5 transfer_prepare --data-dir="{data_dir}".') from exc


def limit_per_class(subset, count):
    if count is None:
        return subset
    labels = np.asarray(subset.dataset.targets)[subset.indices]
    positions = []
    for label in range(len(subset.dataset.classes)):
        matches = np.flatnonzero(labels == label)
        if len(matches) < count:
            raise ValueError(f'Liczba obrazów klasy {label} w podziale to {len(matches)}, '
                             f'a konfiguracja wymaga {count}')
        positions.extend(matches[:count].tolist())
    return Subset(subset.dataset, [subset.indices[position] for position in sorted(positions)])


def make_optimizer(model, config):
    groups = [{'params': model.head.parameters()}]
    if config.frozen_epochs < config.epochs:
        groups.append({'params': model.extractor.parameters(), 'lr': config.extractor_lr})
    return torch.optim.Adam(groups, lr=config.head_lr)


def save_checkpoint(path, metadata, model, epoch, validation_loss):
    partial = path.with_suffix('.pt.part')
    torch.save(dict(metadata, checkpoint_version=CHECKPOINT_VERSION, epoch=epoch,
                    validation_loss=validation_loss, state_dict=model.state_dict()), partial)
    partial.replace(path)


def save_json(path, data):
    partial = path.with_suffix('.json.part')
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    partial.replace(path)


def restore_checkpoint(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get('checkpoint_version') != CHECKPOINT_VERSION:
        raise ValueError(f'Nieobsługiwany checkpoint transfer learningu: {path}')
    config = TransferConfig(**checkpoint['training'])
    model = build_classifier(config.model, config.head_hidden_size)
    model.load_state_dict(checkpoint['state_dict'])
    return checkpoint, config, model.to(device).eval()


def run_training(config, *, data_dir=None, weights_dir=None, device='auto', output_dir=None):
    started_at = perf_counter()
    device = resolve_device(device)
    data_dir = Path(data_dir or DATA_DIR).resolve()
    asset = WEIGHTS[config.model]
    weights = local_weight(config.model, Path(weights_dir or WEIGHTS_DIR))
    data = load_cifar(data_dir, train=True, image_size=config.image_size)
    train, validation = split_training_data(data, config.split_seed)
    train = limit_per_class(train, config.train_per_class)
    validation = limit_per_class(validation, config.validation_per_class)
    # A singleton at 32x32 reaches BatchNorm with only one value per channel.
    drop_singleton = (config.frozen_epochs < config.epochs and config.image_size == 32
                      and len(train) % config.batch_size == 1)
    updates = DataLoader(train, batch_size=config.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(config.seed),
                         drop_last=drop_singleton)
    training_data = DataLoader(train, batch_size=config.batch_size)
    validation_data = DataLoader(validation, batch_size=config.batch_size)

    torch.manual_seed(config.seed)
    model = build_classifier(config.model, config.head_hidden_size, weights).to(device)
    optimizer = make_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()
    metadata = {
        'training': asdict(config), 'classes': list(data.classes), 'data_dir': str(data_dir),
        'device': str(device), 'dataset': 'CIFAR-10', 'optimizer': 'Adam',
        'weights': dict(asdict(asset), id='IMAGENET1K_V1'),
        'normalization': {'mean': IMAGENET_MEAN, 'std': IMAGENET_STD},
        'resize': ({'size': [config.image_size, config.image_size],
                    'interpolation': RESIZE_INTERPOLATION.value, 'antialias': RESIZE_ANTIALIAS}
                   if config.image_size == 224 else None),
        'split_sizes': [len(train), len(validation)], 'drop_singleton': drop_singleton,
        'versions': {'torch': str(torch.__version__), 'torchvision': torchvision.__version__},
    }
    output = new_output(output_dir or RESULTS_DIR)
    save_json(output / 'config.json', metadata)
    np.savez(output / 'split_indices.npz', train=train.indices, validation=validation.indices)
    print(f'Katalog przebiegu: {output}', flush=True)

    history = []
    best = None
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True):
        for epoch in range(1, config.epochs + 1):
            model.freeze_extractor(epoch <= config.frozen_epochs)
            batch_loss = train_one_epoch(updates, model, criterion, optimizer)
            row = {'epoch': epoch, 'mean_batch_loss': batch_loss}
            for name, loader in (('train', training_data), ('validation', validation_data)):
                metrics = evaluate(model, loader, criterion, task='multiclass')
                row.update({f'{name}_{key}': value for key, value in asdict(metrics).items()})
            if not all(math.isfinite(value) for value in row.values()):
                raise FloatingPointError(f'Nieskończona metryka w epoce {epoch}')
            validation_loss = row['validation_loss']
            if best is None or validation_loss < best['validation_loss']:
                save_checkpoint(output / 'best_model.pt', metadata, model, epoch, validation_loss)
                best = row
            history.append(row)
            partial_history = output / 'history.csv.part'
            pd.DataFrame(history).to_csv(partial_history, index=False)
            partial_history.replace(output / 'history.csv')
            print(f'Epoka {epoch}/{config.epochs}: validation loss={validation_loss:.4f}', flush=True)
    save_json(output / 'run_summary.json', {
        'epochs': config.epochs, 'best_epoch': best['epoch'], 'checkpoint': 'best_model.pt',
        'elapsed_seconds': perf_counter() - started_at,
    })
    return output


def run_evaluation(checkpoint_path, *, data_dir=None, device='auto', output_dir=None):
    device = resolve_device(device)
    path = Path(checkpoint_path).resolve()
    checkpoint, config, model = restore_checkpoint(path, device)
    test = load_cifar(Path(data_dir or checkpoint['data_dir']), train=False,
                     image_size=config.image_size)
    if list(test.classes) != checkpoint['classes']:
        raise ValueError('Kolejność klas CIFAR-10 nie zgadza się z checkpointem')
    loader = DataLoader(test, batch_size=config.batch_size)
    metrics, targets, predictions = evaluate_with_predictions(
        model, loader, nn.CrossEntropyLoss(), task='multiclass')
    classes = checkpoint['classes']
    matrix = confusion_matrix(targets, predictions, labels=range(len(classes)))
    output = new_output(output_dir or path.parent / 'test')
    pd.DataFrame([dict(split='test', model=config.model, image_size=config.image_size,
                       epoch=checkpoint['epoch'], checkpoint=str(path), **asdict(metrics))]).to_csv(
        output / 'metrics.csv', index=False)
    pd.DataFrame(matrix, index=pd.Index(classes, name='actual'), columns=classes).to_csv(
        output / 'confusion_matrix.csv')
    predictions_table = pd.DataFrame({
        'test_index': np.arange(len(targets)), 'true_class': [classes[label] for label in targets],
        'predicted_class': [classes[label] for label in predictions],
        'correct': np.equal(targets, predictions),
    })
    predictions_table.to_csv(output / 'predictions.csv', index=False)
    errors = predictions_table.loc[~predictions_table['correct']]
    pairs = errors.groupby(['true_class', 'predicted_class'])['test_index'].agg(['size', 'min'])
    mistakes = pairs.sort_values(['size', 'min'], ascending=[False, True])['min'].head(4)
    hits = predictions_table.loc[predictions_table['correct']].drop_duplicates('true_class')
    save_json(output / 'attribution_samples.json', {
        'test_indices': [*mistakes.tolist(), *hits['test_index'].head(2).tolist()],
    })
    return output
