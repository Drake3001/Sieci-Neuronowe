"""Training and checkpoint selection for image classifiers."""

from dataclasses import asdict
import math
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from lista4.shared import evaluate, train_one_epoch

METRICS = ('loss', 'accuracy', 'f1', 'precision', 'recall')
HISTORY_COLUMNS = (
    'epoch', 'mean_batch_loss',
    *(f'{split}_{metric}' for split in ('train', 'validation') for metric in METRICS),
)


def resolve_device(device):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    resolved = torch.device(device)
    if resolved.type not in ('cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda[:index]')
    if resolved.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable')
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {resolved.index} is unavailable')
    return resolved


def build_model(factory, seed, device):
    torch.manual_seed(seed)
    model = factory()
    if not isinstance(model, nn.Sequential):
        raise TypeError('The model factory must return a fresh nn.Sequential')
    model.to(device).eval()
    # Also materializes LazyLinear before counting parameters or creating Adam.
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 32, 32, device=device))
    if logits.shape != (2, 10) or not logits.is_floating_point():
        raise ValueError('Expected floating-point logits with shape (N, 10)')
    return model


def train_variant(variant, seed, config, device, loaders, directory, metadata, *,
                  optimizer_factory=torch.optim.Adam, starting_model=None, start_epoch=0):
    start = perf_counter()
    history = []
    best = None
    parameter_count = None
    architecture = None
    checkpoint_seconds = 0.0
    status, error = 'completed', ''
    try:
        model = (build_model(variant.build, seed, device)
                 if starting_model is None else starting_model)
        architecture = repr(model)
        parameter_count = sum(p.numel() for p in model.parameters())
        optimizer = optimizer_factory(model.parameters(), lr=config.learning_rate)
        criterion = nn.CrossEntropyLoss()
        updates, train_eval, validation = loaders
        first_epoch = 0 if starting_model is None else start_epoch + 1
        for epoch in range(first_epoch, config.epochs + 1):
            batch_loss = train_one_epoch(updates, model, criterion, optimizer) if epoch else None
            row = {'epoch': epoch, 'mean_batch_loss': batch_loss}
            for split, loader in (('train', train_eval), ('validation', validation)):
                metrics = evaluate(model, loader, criterion, task='multiclass')
                row.update({f'{split}_{key}': value for key, value in asdict(metrics).items()})
            if any(value is not None and not math.isfinite(value) for value in row.values()):
                raise FloatingPointError(f'Nonfinite metric at epoch {epoch}')
            history.append(row)
            is_best = best is None or row['validation_loss'] < best['validation_loss']
            if is_best or epoch == config.epochs:
                saving_started = perf_counter()
                checkpoint = dict(metadata, variant_id=variant.id, seed=seed, epoch=epoch,
                                  architecture=architecture,
                                  validation_loss=row['validation_loss'],
                                  state_dict=model.state_dict())
                if is_best:
                    torch.save(checkpoint, directory / 'best_model.pt')
                    best = row
                if epoch == config.epochs:
                    torch.save(checkpoint, directory / 'last_model.pt')
                checkpoint_seconds += perf_counter() - saving_started
            print(f"{variant.id} [{seed}] {epoch}/{config.epochs}: "
                  f"train loss={row['train_loss']:.4f}, "
                  f"validation loss={row['validation_loss']:.4f}", flush=True)
    except Exception as exc:
        status, error = 'failed', f'{type(exc).__name__}: {exc}'
        print(f'{variant.id} [{seed}]: {error}', flush=True)
    finally:
        elapsed = perf_counter() - start - checkpoint_seconds
        pd.DataFrame(history, columns=HISTORY_COLUMNS).to_csv(directory / 'history.csv', index=False)
    return dict(status=status, error=error, parameter_count=parameter_count,
                architecture=architecture, training_seconds=elapsed,
                **summarize(best, history[-1] if history else None))


def summarize(best, last):
    row = {}
    for point, metrics in (('best', best), ('last', last)):
        for metric in ('epoch', *HISTORY_COLUMNS[2:]):
            row[f'{point}_{metric}'] = metrics.get(metric) if metrics is not None else None
        for metric in METRICS:
            train = row[f'{point}_train_{metric}']
            validation = row[f'{point}_validation_{metric}']
            row[f'{point}_{metric}_gap'] = (
                (validation - train if metric == 'loss' else train - validation)
                if train is not None and validation is not None else None
            )
    return row
