"""Evaluate one or more trained name models on the same held-out split."""

from datetime import datetime
from pathlib import Path
import pickle
from tempfile import mkdtemp

import torch
from torch.utils.data import DataLoader

from lista5.training import resolve_device

from ..data import load_datasets
from ..data.tokenizer import VOCAB
from ..model import NameTransformer
from .analysis import METRIC_COLUMNS, PREDICTION_COLUMNS, analyze_predictions, write_rows


TOKENS = {index: token for token, index in VOCAB.items()}
SUMMARY_COLUMNS = ('directory', 'checkpoint', 'epoch', 'name_count', *METRIC_COLUMNS)


def _load_checkpoint(path, sequence_length, device):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = checkpoint['model_config']
        capacity = config['max_sequence_length']
        if capacity < sequence_length:
            raise ValueError(f'model supports {capacity} positions, but test sequences have length {sequence_length}')
        model = NameTransformer(**config)
        model.load_state_dict(checkpoint['state_dict'])
        epoch = checkpoint['epoch']
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return model.to(device).eval(), epoch


def _prediction_rows(model, loader, device):
    sample_index = 0
    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        targets = batch['target_ids'].to(device)
        with torch.inference_mode():
            log_probs = torch.log_softmax(model(input_ids), dim=-1)
            confidence, predictions = log_probs.max(dim=-1)
            target_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            predictions = predictions.tolist()
            probabilities = confidence.exp().tolist()
            losses = target_nll.tolist()

        for target_ids, predicted_ids, row_probs, row_losses in zip(
            batch['target_ids'].tolist(), predictions, probabilities, losses, strict=True,
        ):
            name = loader.dataset.names[sample_index]
            for position in range(len(name) + 1):
                target, prediction = target_ids[position], predicted_ids[position]
                yield {
                    'sample_index': sample_index, 'name': name, 'position': position,
                    'prefix': name[:position], 'target': TOKENS[target], 'prediction': TOKENS[prediction],
                    'correct': int(target == prediction), 'prediction_probability': row_probs[position],
                    'target_nll': row_losses[position],
                }
            sample_index += 1


def evaluate_checkpoints(checkpoints, *, data_dir, output_dir='results/lista6/test',
                         device='auto', batch_size=64) -> Path:
    """Evaluate every checkpoint on the test split and return the shared result directory."""
    if isinstance(checkpoints, (str, Path)):
        checkpoints = (checkpoints,)
    paths = [Path(checkpoint).resolve() for checkpoint in checkpoints]
    if not paths:
        raise ValueError('Provide at least one checkpoint path')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Checkpoint does not exist: {path}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')

    device = resolve_device(device)
    datasets, manifest = load_datasets(data_dir)
    sequence_length = manifest['config']['sequence_length']
    loader = DataLoader(datasets['test'], batch_size=batch_size, shuffle=False)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=output)).resolve()

    summary = []
    for index, path in enumerate(paths, start=1):
        model, epoch = _load_checkpoint(path, sequence_length, device)
        directory = run / f'{index:02d}_{path.parent.name}_{path.stem}'
        directory.mkdir()
        predictions_path = directory / 'predictions.csv'
        write_rows(predictions_path, PREDICTION_COLUMNS, _prediction_rows(model, loader, device))
        metrics = analyze_predictions(predictions_path)
        summary.append({'directory': directory.name, 'checkpoint': str(path), 'epoch': epoch, **metrics})
        write_rows(run / 'summary.csv', SUMMARY_COLUMNS, summary)

    return run
