"""Restore a name model from a saved training checkpoint."""

import pickle

import torch

from .transformer import NameTransformer


def load_checkpoint(path, device, *, test_sequence_length=None):
    """Return the restored model in evaluation mode and its saved epoch."""
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = checkpoint['model_config']
        capacity = config['max_sequence_length']
        if test_sequence_length is not None and capacity < test_sequence_length:
            raise ValueError(f'model supports {capacity} positions, but test sequences have length {test_sequence_length}')
        model = NameTransformer(**config)
        model.load_state_dict(checkpoint['state_dict'])
        epoch = checkpoint['epoch']
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return model.to(device).eval(), epoch
