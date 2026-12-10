"""Train name Transformers with country-based direct preference optimization."""

from copy import deepcopy
import csv
from datetime import datetime
import math
from pathlib import Path
import random
from sys import float_info
from tempfile import mkdtemp

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from lista5.training import resolve_device

from ..data import load_datasets
from ..data.prepare import write_json
from ..data.tokenizer import PAD, encode_name
from ..evaluation.analysis import write_rows
from ..model.checkpoints import restore_checkpoint, save_checkpoint
from .preferences import (PAIR_COLUMNS, PAIR_GROUPS, country_groups, match_pairs,
                          pair_rows, prefer_country_count)


PAIR_SPLITS = ('train', 'validation')
TEST_GROUPS = ('all', *PAIR_GROUPS)
HISTORY_COLUMNS = ('epoch', 'train_dpo_loss', 'validation_dpo_loss', 'validation_perplexity',
                   *(f'test_{group}_{metric}' for group in TEST_GROUPS
                     for metric in ('name_count', 'token_count', 'cross_entropy', 'perplexity')))


def sequence_log_probs(logits, targets):
    """Sum the log-probabilities of the observed targets, including EOS."""
    log_probs = logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return log_probs.masked_fill(targets.eq(PAD), 0).sum(dim=-1)


def dpo_losses(policy_margin, reference_margin, orientation, beta):
    """Compute one DPO loss per pair in the chosen-minus-rejected direction."""
    return -F.logsigmoid(beta * orientation * (policy_margin - reference_margin))


def _pair_margins(model, inputs, targets):
    scores = sequence_log_probs(model(inputs.flatten(0, 1)), targets.flatten(0, 1))
    country, other = scores.reshape(-1, 2).unbind(dim=1)
    return country - other


@torch.no_grad()
def _encode_pairs(reference, pairs, max_name_length, batch_size, device):
    inputs, targets = zip(*(encode_name(name, max_name_length) for pair in pairs for name in pair),
                          strict=True)
    dataset = TensorDataset(torch.tensor(inputs).reshape(len(pairs), 2, -1),
                            torch.tensor(targets).reshape(len(pairs), 2, -1))
    margins = [_pair_margins(reference, batch_inputs.to(device), batch_targets.to(device)).cpu()
               for batch_inputs, batch_targets in DataLoader(dataset, batch_size=batch_size)]
    return (*dataset.tensors, torch.cat(margins))


def _run_pair_epoch(model, loader, device, beta, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for inputs, targets, reference, orientation in loader:
            policy = _pair_margins(model, inputs.to(device), targets.to(device))
            losses = dpo_losses(policy, reference.to(device), orientation.to(device), beta)
            loss = losses.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite DPO loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += losses.detach().sum().item()
    return total / len(loader.dataset)


@torch.inference_mode()
def _name_stats(model, loader, device):
    model.eval()
    losses, counts = [], []
    for batch in loader:
        targets = batch['target_ids'].to(device)
        scores = sequence_log_probs(model(batch['input_ids'].to(device)), targets)
        losses.append(-scores.cpu().double())
        counts.append(batch['target_mask'].sum(dim=-1))
    return torch.cat(losses), torch.cat(counts)


def _token_metrics(losses, counts):
    token_count = counts.sum().item()
    cross_entropy = losses.sum().item() / token_count if token_count else None
    if cross_entropy is not None and not math.isfinite(cross_entropy):
        raise ValueError('Nonfinite cross-entropy')
    return {
        'name_count': len(counts),
        'token_count': token_count,
        'cross_entropy': cross_entropy,
        'perplexity': math.exp(cross_entropy) if cross_entropy is not None else None,
    }


def _test_metrics(model, loader, group_masks, device):
    losses, counts = _name_stats(model, loader, device)
    stats = {'all': _token_metrics(losses, counts)}
    for group, mask in group_masks.items():
        stats[group] = _token_metrics(losses[mask], counts[mask])
    return {f'test_{group}_{metric}': value for group, metrics in stats.items()
            for metric, value in metrics.items()}


def _probabilities(values):
    if isinstance(values, str):
        values = values.split(',')
    if not isinstance(values, (tuple, list)):
        values = (values,)
    try:
        probabilities = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('probabilities must be numbers between 0.5 and 1 (exclusive)') from exc
    if (not probabilities or any(not 0.5 < probability < 1 for probability in probabilities)
            or len(set(probabilities)) != len(probabilities)):
        raise ValueError('probabilities must be distinct numbers between 0.5 and 1 (exclusive)')
    return probabilities


def _train_variant(directory, model, model_config, pair_loaders, name_loaders, group_masks, *,
                   baseline, device, epochs, beta, learning_rate):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = math.inf
    history = [baseline]
    with (directory / 'history.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerow(baseline)
        stream.flush()
        for epoch in range(1, epochs + 1):
            train_loss = _run_pair_epoch(model, pair_loaders['train'], device, beta, optimizer)
            validation_loss = _run_pair_epoch(model, pair_loaders['validation'], device, beta)
            validation = _token_metrics(*_name_stats(model, name_loaders['validation'], device))
            row = {
                'epoch': epoch, 'train_dpo_loss': train_loss, 'validation_dpo_loss': validation_loss,
                'validation_perplexity': validation['perplexity'],
                **_test_metrics(model, name_loaders['test'], group_masks, device),
            }
            if validation_loss < best_loss:
                save_checkpoint(directory / 'best_model.pt', model, model_config, row)
                best_loss = validation_loss
            if epoch == epochs:
                save_checkpoint(directory / 'last_model.pt', model, model_config, row)
            writer.writerow(row)
            stream.flush()
            history.append(row)
    return history


def train_dpo(data_dir, checkpoint, *, country='PL', probabilities=(0.60, 0.75, 0.90),
              epochs=5, beta=0.1, learning_rate=1e-4, batch_size=64, seed=42, device='auto',
              output_dir='results/lista6/dpo') -> Path:
    """Train the requested preference variants and return their shared run directory."""
    probabilities = _probabilities(probabilities)
    for field, value in (('epochs', epochs), ('batch_size', batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{field} must be a positive integer')
    for field, value in (('beta', beta), ('learning_rate', learning_rate)):
        if type(value) not in (int, float) or not 0 < value <= float_info.max:
            raise ValueError(f'{field} must be finite and positive')
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an integer in [0, 2**64)')
    if not isinstance(country, str):
        raise ValueError('country must be a country code')
    country = country.strip().upper()
    device = resolve_device(device)
    data_dir, checkpoint = Path(data_dir).resolve(), Path(checkpoint).resolve()
    datasets, manifest = load_datasets(data_dir)
    config = manifest['config']
    reference, reference_epoch, model_config = restore_checkpoint(
        checkpoint, device, sequence_length=config['sequence_length'],
    )
    reference.requires_grad_(False)
    groups = country_groups(datasets, manifest, country)

    rng = random.Random(seed)
    pairs = {split: match_pairs(datasets[split], groups[split], rng) for split in PAIR_SPLITS}
    for split, matched in pairs.items():
        if not matched:
            raise ValueError(f'{split}: no equal-length pairs for country {country}')
    encoded = {split: _encode_pairs(reference, matched, config['max_name_length'], batch_size, device)
               for split, matched in pairs.items()}
    name_loaders = {split: DataLoader(datasets[split], batch_size=batch_size)
                    for split in ('validation', 'test')}
    group_masks = {group: torch.tensor([label == group for label in groups['test']])
                   for group in PAIR_GROUPS}
    validation = _token_metrics(*_name_stats(reference, name_loaders['validation'], device))
    baseline = {'epoch': 0, 'train_dpo_loss': math.log(2), 'validation_dpo_loss': math.log(2),
                'validation_perplexity': validation['perplexity'],
                **_test_metrics(reference, name_loaders['test'], group_masks, device)}

    variants = []
    for index, probability in enumerate(probabilities, start=1):
        counts = {}
        for split, matched in pairs.items():
            wins = prefer_country_count(probability, len(matched))
            counts[split] = {'pair_count': len(matched), 'country_wins': wins,
                             'realized_probability': wins / len(matched)}
        variants.append({'directory': f'{index:02d}_p{probability:g}', 'probability': probability,
                         'splits': counts})

    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=parent)).resolve()
    write_json(run / 'config.json', {
        'data_dir': str(data_dir), 'checkpoint': str(checkpoint), 'reference_epoch': reference_epoch,
        'country': country, 'epochs': epochs, 'beta': beta, 'learning_rate': learning_rate,
        'batch_size': batch_size, 'seed': seed, 'device': str(device), 'variants': variants,
    })
    histories = []
    for variant in variants:
        directory = run / variant['directory']
        directory.mkdir()
        pair_loaders = {}
        for split, matched in pairs.items():
            wins = variant['splits'][split]['country_wins']
            write_rows(directory / f'{split}_pairs.csv', PAIR_COLUMNS, pair_rows(matched, wins))
            orientation = torch.ones(len(matched))
            orientation[wins:] = -1
            pair_loaders[split] = DataLoader(
                TensorDataset(*encoded[split], orientation), batch_size=batch_size, shuffle=split == 'train',
                generator=torch.Generator().manual_seed(seed) if split == 'train' else None,
            )
        history = _train_variant(directory, deepcopy(reference).requires_grad_(True), model_config,
                                 pair_loaders, name_loaders, group_masks, baseline=baseline,
                                 device=device, epochs=epochs, beta=beta, learning_rate=learning_rate)
        histories.append((variant['probability'], history))

    from .dpo_plots import plot_dpo_histories

    plot_dpo_histories(histories, country, run / 'plots')
    return run
