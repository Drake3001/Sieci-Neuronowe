"""Train named configurations and save token-level metrics and model weights."""

import csv
from datetime import datetime
import math
from pathlib import Path
import re
from tempfile import mkdtemp

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lista5.training import resolve_device

from ..data import create_loaders
from ..data.prepare import write_json
from ..data.tokenizer import PAD
from ..model import NameTransformer


DEFAULTS = {
    'd_model': 8, 'num_layers': 2, 'output_hidden_dim': None,
    'epochs': 10, 'batch_size': 64, 'learning_rate': 0.001,
}
HISTORY_COLUMNS = ('epoch', *(f'{split}_{metric}'
                              for split in ('train', 'validation')
                              for metric in ('loss', 'perplexity', 'accuracy')))


def _resolve_models(models):
    if not isinstance(models, dict) or not models:
        raise ValueError('models must be a nonempty dictionary of named configurations')

    configurations = {}
    for name, overrides in models.items():
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
            raise ValueError(f'Invalid model name: {name!r}')
        if not isinstance(overrides, dict) or overrides.keys() - DEFAULTS.keys():
            raise ValueError(f'{name}: expected a dictionary with options from {", ".join(DEFAULTS)}')

        config = DEFAULTS | overrides
        for field in ('d_model', 'num_layers', 'epochs', 'batch_size'):
            if type(config[field]) is not int or config[field] < 1:
                raise ValueError(f'{name}: {field} must be a positive integer')
        hidden_dim = config['output_hidden_dim']
        if hidden_dim is not None and (type(hidden_dim) is not int or hidden_dim < 1):
            raise ValueError(f'{name}: output_hidden_dim must be a positive integer or null')
        learning_rate = config['learning_rate']
        if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError(f'{name}: learning_rate must be finite and positive')
        configurations[name] = config
    return configurations


@torch.inference_mode()
def _evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    token_count = 0
    for batch in loader:
        targets = batch['target_ids'].to(device).flatten()
        logits = model(batch['input_ids'].to(device)).flatten(0, 1)
        mask = targets.ne(PAD)
        loss_sum += F.cross_entropy(logits, targets, ignore_index=PAD, reduction='sum').item()
        correct += ((logits.argmax(dim=-1) == targets) & mask).sum().item()
        token_count += mask.sum().item()

    loss = loss_sum / token_count
    if not math.isfinite(loss):
        raise FloatingPointError('Nonfinite evaluation loss')
    return {'loss': loss, 'perplexity': math.exp(loss), 'accuracy': correct / token_count}


def _save_checkpoint(path, model, model_config, row):
    staging = path.with_suffix('.tmp')
    torch.save({
        'model_config': model_config,
        'epoch': row['epoch'],
        'validation_perplexity': row['validation_perplexity'],
        'state_dict': model.state_dict(),
    }, staging)
    staging.replace(path)


def _train_model(directory, config, loaders, sequence_length, device, seed):
    torch.manual_seed(seed)
    model_config = {
        'd_model': config['d_model'],
        'num_layers': config['num_layers'],
        'max_sequence_length': sequence_length,
        'output_hidden_dim': config['output_hidden_dim'],
    }
    model = NameTransformer(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    train_eval = DataLoader(loaders['train'].dataset, batch_size=config['batch_size'])

    best_perplexity = math.inf
    with (directory / 'history.csv').open('w', encoding='utf-8', newline='') as stream:
        history = csv.DictWriter(stream, fieldnames=HISTORY_COLUMNS)
        history.writeheader()
        for epoch in range(1, config['epochs'] + 1):
            model.train()
            for batch in loaders['train']:
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch['input_ids'].to(device)).flatten(0, 1)
                targets = batch['target_ids'].to(device).flatten()
                loss = F.cross_entropy(logits, targets, ignore_index=PAD)
                loss.backward()
                optimizer.step()

            row = {'epoch': epoch}
            for split, loader in (('train', train_eval), ('validation', loaders['validation'])):
                metrics = _evaluate(model, loader, device)
                row.update({f'{split}_{metric}': value for metric, value in metrics.items()})

            if row['validation_perplexity'] < best_perplexity:
                _save_checkpoint(directory / 'best_model.pt', model, model_config, row)
                best_perplexity = row['validation_perplexity']
            if epoch == config['epochs']:
                _save_checkpoint(directory / 'last_model.pt', model, model_config, row)
            history.writerow(row)
            stream.flush()


def train_models(models, *, data_dir, output_dir='results/lista6', device='auto', seed=42) -> Path:
    """Train each named configuration and return the shared run directory."""
    configurations = _resolve_models(models)
    device = resolve_device(device)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an integer in [0, 2**64)')

    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=output_dir)).resolve()
    write_json(run_dir / 'config.json', {
        'data_dir': str(data_dir),
        'device': str(device),
        'seed': seed,
        'models': configurations,
    })

    for name, config in configurations.items():
        loaders, manifest = create_loaders(data_dir, batch_size=config['batch_size'], seed=seed)
        directory = run_dir / name
        directory.mkdir()
        sequence_length = manifest['config']['sequence_length']
        _train_model(directory, config, loaders, sequence_length, device, seed)

    return run_dir
