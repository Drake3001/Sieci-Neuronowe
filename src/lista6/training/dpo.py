"""Train name Transformers with country-based direct preference optimization."""

from copy import deepcopy
import csv
from datetime import datetime
from itertools import islice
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
                          nested_preferences, pair_rows, prefer_country_count)


PAIR_SPLITS = ('train', 'validation')
TEST_GROUPS = ('all', *PAIR_GROUPS)
HISTORY_COLUMNS = ('epoch', 'step', 'train_dpo_loss', 'validation_dpo_loss', 'validation_perplexity',
                   'validation_country_only_perplexity',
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
    first, second = scores.reshape(-1, 2).unbind(dim=1)
    return first - second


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
    count = 0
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
            count += len(losses)
    return total / count


@torch.inference_mode()
def _name_stats(model, loader, device):
    model.eval()
    losses, counts = [], []
    for inputs, targets in loader:
        scores = sequence_log_probs(model(inputs.to(device)), targets.to(device))
        losses.append(-scores.cpu().double())
        counts.append(targets.ne(PAD).sum(dim=-1))
    return torch.cat(losses), torch.cat(counts)


def _name_loader(dataset, batch_size):
    inputs, targets = zip(*(encode_name(name, dataset.max_name_length) for name in dataset.names),
                          strict=True)
    return DataLoader(TensorDataset(torch.tensor(inputs), torch.tensor(targets)), batch_size=batch_size)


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


def _validation_metrics(model, loader, country_mask, device):
    losses, counts = _name_stats(model, loader, device)
    return {'validation_perplexity': _token_metrics(losses, counts)['perplexity'],
            'validation_country_only_perplexity': _token_metrics(losses[country_mask],
                                                                counts[country_mask])['perplexity']}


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


def _pair_sizes(values, available):
    if values is None:
        return [available]
    if isinstance(values, str):
        values = values.split(',')
    if not isinstance(values, (tuple, list)):
        values = [values]
    sizes = []
    for value in values:
        value = value.strip() if isinstance(value, str) else value
        if value == 'all':
            sizes.append(available)
        elif type(value) is int or (isinstance(value, str) and value.isascii() and value.isdecimal()):
            sizes.append(int(value))
        else:
            raise ValueError('pair_sizes must contain positive integers or all')
    if not sizes or any(not 1 <= size <= available for size in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError(f'pair_sizes must resolve to distinct sizes between 1 and {available}')
    return sorted(sizes)


def _shuffled_indices(size, seed):
    generator = torch.Generator().manual_seed(seed)
    while True:
        yield from torch.randperm(size, generator=generator).tolist()


def _training_intervals(loader, epochs, max_steps, eval_every_steps):
    if max_steps is None:
        for epoch in range(1, epochs + 1):
            yield epoch * len(loader), loader
        return
    batches = iter(loader)
    step = 0
    while step < max_steps:
        interval = min(eval_every_steps, max_steps - step)
        step += interval
        yield step, islice(batches, interval)


def _checkpoint_score(row, baseline, max_increase):
    if max_increase is None:
        return row['validation_dpo_loss'] if row['epoch'] else math.inf
    if row['validation_perplexity'] > baseline['validation_perplexity'] * (1 + max_increase):
        return math.inf
    return row['validation_country_only_perplexity']


def _train_variant(directory, model, model_config, pair_loaders, name_loaders, group_masks, *,
                   baseline, device, epochs, beta, learning_rate, max_steps, eval_every_steps,
                   max_validation_perplexity_increase):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best = baseline
    best_score = _checkpoint_score(best, baseline, max_validation_perplexity_increase)
    if max_validation_perplexity_increase is not None:
        save_checkpoint(directory / 'best_model.pt', model, model_config, best)
    with (directory / 'history.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        writer.writerow(baseline)
        stream.flush()
        intervals = _training_intervals(pair_loaders['train'], epochs, max_steps, eval_every_steps)
        for epoch, (step, batches) in enumerate(intervals, start=1):
            train_loss = _run_pair_epoch(model, batches, device, beta, optimizer)
            validation_loss = _run_pair_epoch(model, pair_loaders['validation'], device, beta)
            row = {
                'epoch': epoch, 'step': step, 'train_dpo_loss': train_loss, 'validation_dpo_loss': validation_loss,
                **_validation_metrics(model, name_loaders['validation'],
                                      group_masks['validation']['country_only'], device),
                **_test_metrics(model, name_loaders['test'], group_masks['test'], device),
            }
            score = _checkpoint_score(row, baseline, max_validation_perplexity_increase)
            if score < best_score:
                save_checkpoint(directory / 'best_model.pt', model, model_config, row)
                best, best_score = row, score
            writer.writerow(row)
            stream.flush()
        save_checkpoint(directory / 'last_model.pt', model, model_config, row)
    return best


def train_dpo(data_dir, checkpoint, *, country='PL', probabilities=(0.60, 0.75, 0.90),
              epochs=5, beta=0.1, learning_rate=1e-4, batch_size=64, seed=42, device='auto',
              output_dir='results/lista6/dpo', pair_sizes=None, max_steps=None, eval_every_steps=None,
              max_validation_perplexity_increase=None, generation_count=None) -> Path:
    """Train the requested preference variants and return their shared run directory."""
    probabilities = _probabilities(probabilities)
    for field, value in (('epochs', epochs), ('batch_size', batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{field} must be a positive integer')
    for field, value in (('max_steps', max_steps), ('eval_every_steps', eval_every_steps),
                         ('generation_count', generation_count)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'{field} must be a positive integer')
    if (max_steps is None) != (eval_every_steps is None):
        raise ValueError('Specify max_steps and eval_every_steps together')
    if max_validation_perplexity_increase is not None and (
        type(max_validation_perplexity_increase) not in (int, float)
        or not 0 <= max_validation_perplexity_increase <= float_info.max
    ):
        raise ValueError('max_validation_perplexity_increase must be finite and nonnegative')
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
    sizes = _pair_sizes(pair_sizes, len(pairs['train']))
    if generation_count is None and len(sizes) > 1:
        generation_count = 2048
    pairs['train'] = pairs['train'][:sizes[-1]]
    encoded = {split: _encode_pairs(reference, matched, config['max_name_length'], batch_size, device)
               for split, matched in pairs.items()}
    name_loaders = {split: _name_loader(datasets[split], max(256, batch_size))
                    for split in ('validation', 'test')}
    group_masks = {
        split: {group: torch.tensor([label == group for label in groups[split]]) for group in PAIR_GROUPS}
        for split in name_loaders
    }
    baseline = {'epoch': 0, 'step': 0, 'train_dpo_loss': math.log(2), 'validation_dpo_loss': math.log(2),
                **_validation_metrics(reference, name_loaders['validation'],
                                      group_masks['validation']['country_only'], device),
                **_test_metrics(reference, name_loaders['test'], group_masks['test'], device)}

    variants = []
    for index, probability in enumerate(probabilities, start=1):
        for size in sizes:
            counts = {}
            for split, count in (('train', size), ('validation', len(pairs['validation']))):
                wins = prefer_country_count(probability, count)
                counts[split] = {'pair_count': count, 'country_wins': wins,
                                 'realized_probability': wins / count}
            directory = f'{index:02d}_p{probability:g}'
            if len(sizes) > 1:
                directory += f'_{size}_pairs'
            variants.append({'directory': directory, 'probability': probability, 'splits': counts})

    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=parent)).resolve()
    write_json(run / 'config.json', {
        'data_dir': str(data_dir), 'checkpoint': str(checkpoint), 'reference_epoch': reference_epoch,
        'country': country, 'epochs': epochs, 'beta': beta, 'learning_rate': learning_rate,
        'batch_size': batch_size, 'seed': seed, 'device': str(device), 'variants': variants,
        'max_steps': max_steps, 'eval_every_steps': eval_every_steps,
        'max_validation_perplexity_increase': max_validation_perplexity_increase,
        'generation': {'count': generation_count, 'temperature': 0.8, 'top_k': 5, 'seed': 42},
    })
    summary = []
    for variant in variants:
        directory = run / variant['directory']
        directory.mkdir()
        pair_loaders = {}
        for split, matched in pairs.items():
            count = variant['splits'][split]['pair_count']
            wins = variant['splits'][split]['country_wins']
            if split == 'train' and len(sizes) > 1:
                labels = nested_preferences(variant['probability'], sizes, random.Random(seed))[:count]
            else:
                labels = [True] * wins + [False] * (count - wins)
            write_rows(directory / f'{split}_pairs.csv', PAIR_COLUMNS, pair_rows(matched[:count], labels))
            orientation = torch.tensor(labels, dtype=torch.float32).mul_(2).sub_(1)
            dataset = TensorDataset(*(tensor[:count] for tensor in encoded[split]), orientation)
            if split == 'train' and max_steps is not None:
                sampler = islice(_shuffled_indices(count, seed), max_steps * batch_size)
                pair_loaders[split] = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
            else:
                pair_loaders[split] = DataLoader(
                    dataset, batch_size=batch_size, shuffle=split == 'train',
                    generator=torch.Generator().manual_seed(seed) if split == 'train' else None,
                )
        selected = _train_variant(
            directory, deepcopy(reference).requires_grad_(True), model_config, pair_loaders,
            name_loaders, group_masks, baseline=baseline, device=device, epochs=epochs,
            beta=beta, learning_rate=learning_rate, max_steps=max_steps, eval_every_steps=eval_every_steps,
            max_validation_perplexity_increase=max_validation_perplexity_increase,
        )
        summary.append({'variant': variant['directory'], 'probability': variant['probability'],
                        'train_pair_count': variant['splits']['train']['pair_count'], **selected})

    from .dpo_plots import plot_dpo_run
    from .dpo_summary import write_dpo_summary

    write_dpo_summary(run, baseline, summary, checkpoint, datasets, groups, generation_count, device)
    plot_dpo_run(run)
    return run
