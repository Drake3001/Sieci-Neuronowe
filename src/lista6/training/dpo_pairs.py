"""Fine-tune a name model on manually chosen pairs of sampled names."""

from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.utils.data import DataLoader, TensorDataset

from lista5.training import resolve_device

from ..data import load_datasets
from ..data.prepare import write_json
from ..data.tokenizer import valid_name
from ..evaluation.analysis import write_rows
from ..model.checkpoints import restore_checkpoint, save_checkpoint
from .dpo import _encode_pairs, _name_loader, _name_stats, _pair_margins, _run_pair_epoch, _test_metrics, _token_metrics


def _read_pairs(path, maximum, held_out_names):
    source = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(source, dict):
        raise ValueError(f'{path}: expected an object with train and test splits')
    train_names = set()
    splits = {}
    for split in ('train', 'test'):
        pairs = source.get(split)
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f'{path}: {split} must contain at least one pair')
        splits[split] = []
        for pair in pairs:
            names = tuple(pair.get(key) for key in ('chosen', 'rejected')) if isinstance(pair, dict) else ()
            if len(names) != 2 or any(not isinstance(name, str) or not valid_name(name, maximum) for name in names):
                raise ValueError(f'{path}: {split} pairs must contain two valid normalized names')
            chosen, rejected = names
            if chosen == rejected:
                raise ValueError(f'{path}: a pair must contain two different names')
            if split == 'train':
                if held_out_names.intersection(names):
                    raise ValueError(f'{path}: a training pair contains a name from validation or test')
                train_names.update(names)
            elif train_names.intersection(names):
                raise ValueError(f'{path}: train and test pairs contain a shared name')
            splits[split].append(names)
    return source, splits


@torch.inference_mode()
def _held_out_scores(model, loader, device):
    model.eval()
    return torch.cat([_pair_margins(model, inputs.to(device), targets.to(device)).cpu()
                      for inputs, targets, _ in loader])


def train_dpo_pairs(data_dir, checkpoint, pairs_path, *, epochs=10, beta=0.1, learning_rate=1e-4,
                    batch_size=4, seed=42, device='auto', output_dir='results/lista6/dpo-pairs') -> Path:
    """Train on curated preference pairs and compare held-out scores before and after."""
    for field, value in (('epochs', epochs), ('batch_size', batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{field} must be a positive integer')
    for field, value in (('beta', beta), ('learning_rate', learning_rate)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{field} must be finite and positive')
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an integer in [0, 2**64)')

    data_dir, checkpoint, pairs_path = (Path(path).resolve() for path in (data_dir, checkpoint, pairs_path))
    datasets, manifest = load_datasets(data_dir)
    maximum = manifest['config']['max_name_length']
    held_out_names = set(datasets['validation'].names) | set(datasets['test'].names)
    source, pairs = _read_pairs(pairs_path, maximum, held_out_names)
    device = resolve_device(device)
    reference, reference_epoch, config = restore_checkpoint(checkpoint, device, sequence_length=maximum + 1)
    reference.requires_grad_(False)
    policy = deepcopy(reference).requires_grad_(True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    encoded_train = _encode_pairs(reference, pairs['train'], maximum, batch_size, device)
    train = DataLoader(
        TensorDataset(*encoded_train, torch.ones(len(pairs['train']))), batch_size=batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    encoded_test = _encode_pairs(reference, pairs['test'], maximum, batch_size, device)
    test_pairs = DataLoader(TensorDataset(*encoded_test), batch_size=batch_size)
    corpus_test = _name_loader(datasets['test'], 256)
    history = [{'epoch': 0, 'train_dpo_loss': math.log(2)}]
    for epoch in range(1, epochs + 1):
        loss = _run_pair_epoch(policy, train, device, beta, optimizer)
        history.append({'epoch': epoch, 'train_dpo_loss': loss})

    before_margins = encoded_test[-1].tolist()
    after_margins = _held_out_scores(policy, test_pairs, device).tolist()
    metrics = []
    for label, model, margins in (('baseline', reference, before_margins), ('dpo', policy, after_margins)):
        metrics.append({
            'model': label, 'preferred_wins': sum(margin > 0 for margin in margins),
            'pair_count': len(margins), 'mean_margin': sum(margins) / len(margins),
            **_test_metrics(model, corpus_test, {}, device),
        })
    comparisons = [
        {'chosen': chosen, 'rejected': rejected, 'margin_before': before, 'margin_after': after,
         'margin_change': after - before}
        for (chosen, rejected), before, after in zip(pairs['test'], before_margins, after_margins, strict=True)
    ]
    validation = _token_metrics(*_name_stats(policy, _name_loader(datasets['validation'], 256), device))

    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=parent)).resolve()
    write_json(run / 'config.json', {
        'data_dir': str(data_dir), 'checkpoint': str(checkpoint), 'reference_epoch': reference_epoch,
        'pairs_path': str(pairs_path), 'epochs': epochs, 'batch_size': batch_size,
        'steps': epochs * len(train), 'beta': beta, 'learning_rate': learning_rate,
        'seed': seed, 'device': str(device),
    })
    write_json(run / 'pairs.json', source)
    write_rows(run / 'history.csv', history[0], history)
    write_rows(run / 'summary.csv', metrics[0], metrics)
    write_rows(run / 'test_pairs.csv', comparisons[0], comparisons)
    save_checkpoint(run / 'last_model.pt', policy, config,
                    {'epoch': epochs, 'validation_perplexity': validation['perplexity']})
    return run
