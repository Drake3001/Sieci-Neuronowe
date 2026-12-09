"""Compute token-level metrics and diagnostic tables from a prediction CSV."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import math
from pathlib import Path

from ..data.tokenizer import VOCAB


PREDICTION_COLUMNS = (
    'sample_index', 'name', 'position', 'prefix', 'target', 'prediction',
    'correct', 'prediction_probability', 'target_nll',
)
METRIC_COLUMNS = ('token_count', 'loss', 'perplexity', 'accuracy')
TABLE_NAMES = ('metrics.csv', 'confusion_matrix.csv', 'by_position.csv', 'by_name_length.csv')


def write_rows(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class _TokenMetrics:
    count: int = 0
    correct: int = 0
    loss_sum: float = 0.0

    def update(self, nll, correct):
        self.count += 1
        self.correct += correct
        self.loss_sum += nll

    def as_row(self):
        loss = self.loss_sum / self.count
        return {
            'token_count': self.count, 'loss': loss,
            'perplexity': math.exp(loss), 'accuracy': self.correct / self.count,
        }


def analyze_predictions(predictions_path) -> dict:
    """Write analysis tables beside a saved prediction CSV and return its overall metrics."""
    path = Path(predictions_path)
    if any((path.parent / name).resolve() == path.resolve() for name in TABLE_NAMES):
        raise ValueError(f'{path}: use a predictions CSV with a name distinct from the output tables')
    overall = _TokenMetrics()
    by_position = defaultdict(_TokenMetrics)
    by_length = defaultdict(_TokenMetrics)
    confusion = Counter()
    samples = set()

    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(PREDICTION_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path}: missing required prediction columns')
        for row in reader:
            try:
                nll = float(row['target_nll'])
                position = int(row['position'])
                length = len(row['name'])
                sample = int(row['sample_index'])
                target, prediction = row['target'], row['prediction']
                if not math.isfinite(nll) or nll < 0:
                    raise ValueError('target_nll must be finite and nonnegative')
                if sample < 0 or not 0 <= position <= length:
                    raise ValueError('invalid sample index or token position')
                if target not in VOCAB or target in ('PAD', 'BOS') or prediction not in VOCAB:
                    raise ValueError('invalid target or predicted token')
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{reader.line_num}: {exc}') from exc

            correct = target == prediction
            samples.add(sample)
            confusion[target, prediction] += 1
            for metrics in (overall, by_position[position], by_length[length]):
                metrics.update(nll, correct)

    if not overall.count:
        raise ValueError(f'{path}: no predictions to analyze')

    metrics = {'name_count': len(samples), **overall.as_row()}
    output = path.parent
    write_rows(output / 'metrics.csv', ('name_count', *METRIC_COLUMNS), [metrics])
    write_rows(output / 'confusion_matrix.csv', ('target', *VOCAB), (
        {'target': target, **{prediction: confusion[target, prediction] for prediction in VOCAB}}
        for target in VOCAB
    ))
    for filename, column, groups in (
        ('by_position.csv', 'position', by_position),
        ('by_name_length.csv', 'name_length', by_length),
    ):
        write_rows(output / filename, (column, *METRIC_COLUMNS), (
            {column: group, **groups[group].as_row()} for group in sorted(groups)
        ))
    return metrics
