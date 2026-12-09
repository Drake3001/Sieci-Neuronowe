"""Offline datasets and reproducible loaders for next-character prediction."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .prepare import SPLITS
from .tokenizer import NORMALIZATION_VERSION, PAD, VOCAB, encode_name, valid_name


class NamesDataset(Dataset):
    def __init__(self, names, max_name_length=16):
        if type(max_name_length) is not int or max_name_length < 1:
            raise ValueError('max_name_length must be a positive integer')
        self.names = tuple(names)
        self.max_name_length = max_name_length
        if not all(valid_name(name, max_name_length) for name in self.names):
            raise ValueError('Dataset contains invalid or too long normalized names')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        inputs, targets = encode_name(self.names[index], self.max_name_length)
        targets = torch.tensor(targets, dtype=torch.long)
        return {'input_ids': torch.tensor(inputs, dtype=torch.long),
                'target_ids': targets, 'target_mask': targets.ne(PAD)}


def load_datasets(data_dir):
    """Read and validate the saved vocabulary, splits and configuration."""
    root = Path(data_dir)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    vocab = json.loads((root / 'vocab.json').read_text(encoding='utf-8'))
    if (manifest['format_version'] != 1 or
            manifest['normalization_version'] != NORMALIZATION_VERSION or vocab != VOCAB):
        raise ValueError('Unsupported dataset format, normalization version or vocabulary')
    maximum = manifest['config']['max_name_length']
    if manifest['config']['sequence_length'] != maximum + 1:
        raise ValueError('Sequence length does not match max_name_length + 1')
    datasets = {}
    seen = set()
    for split in SPLITS:
        names = (root / f'{split}.txt').read_text(encoding='utf-8').splitlines()
        if not names or len(names) != manifest['split_sizes'][split]:
            raise ValueError(f'{split}: empty split or count does not match manifest')
        unique = set(names)
        if len(unique) != len(names) or seen.intersection(unique):
            raise ValueError(f'{split}: duplicate names within or between splits')
        seen.update(unique)
        datasets[split] = NamesDataset(names, maximum)
    return datasets, manifest


def create_loaders(data_dir, *, batch_size=64, seed=None):
    """Return train/validation/test loaders and manifest; shuffle only train."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    datasets, manifest = load_datasets(data_dir)
    seed = manifest['config']['seed'] if seed is None else seed
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an integer in [0, 2**64)')
    loaders = {
        split: DataLoader(dataset, batch_size=batch_size, shuffle=split == 'train',
                          generator=torch.Generator().manual_seed(seed) if split == 'train' else None,
                          drop_last=False, num_workers=0)
        for split, dataset in datasets.items()
    }
    return loaders, manifest
