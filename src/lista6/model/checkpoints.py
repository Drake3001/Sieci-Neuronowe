"""Restore a name model from a saved training checkpoint."""

import pickle

import torch

from .transformer import NameTransformer


def load_checkpoint(path, device, *, test_sequence_length=None):
    """Return the restored model in evaluation mode and its saved epoch."""
    model, epoch, _ = restore_checkpoint(path, device, sequence_length=test_sequence_length)
    return model, epoch


def restore_checkpoint(path, device, *, sequence_length=None):
    """Return the restored model, saved epoch and constructor configuration."""
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = checkpoint['model_config']
        capacity = config['max_sequence_length']
        if sequence_length is not None and capacity < sequence_length:
            raise ValueError(f'model supports {capacity} positions, but test sequences have length {sequence_length}')
        model = NameTransformer(**config)
        model.load_state_dict(checkpoint['state_dict'])
        epoch = checkpoint['epoch']
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return model.to(device).eval(), epoch, config


def save_checkpoint(path, model, model_config, row):
    """Save model weights and metadata in the format shared by Lista 6 commands."""
    staging = path.with_suffix('.tmp')
    torch.save({
        'model_config': model_config,
        'epoch': row['epoch'],
        'validation_perplexity': row['validation_perplexity'],
        'state_dict': model.state_dict(),
    }, staging)
    staging.replace(path)
