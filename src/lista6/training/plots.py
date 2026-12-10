"""Compare saved training and validation curves across a Lista 6 run."""

from pathlib import Path

import pandas as pd

from lista5.architecture.report import plot_history


METRICS = (
    ('loss', 'Cross-entropy'),
    ('perplexity', 'Perplexity'),
    ('accuracy', 'Trafność następnego tokena'),
)


def plot_training_run(run_dir, *, output_dir=None) -> Path:
    """Plot all available variant histories and return the figure directory."""
    run = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else run / 'plots'
    columns = {'epoch', *(f'{split}_{metric}' for split in ('train', 'validation') for metric, _ in METRICS)}
    series = []
    for path in sorted(run.glob('*/history.csv')):
        history = pd.read_csv(path)
        if missing := columns - set(history.columns):
            raise ValueError(f'{path}: brak kolumn {", ".join(sorted(missing))}')
        if not history.empty:
            series.append((path.parent.name, history, '-'))

    if not series:
        raise ValueError(f'{run}: brak zapisanych epok w plikach history.csv')

    plot_history(series, 'Transformer imion — porównanie wariantów', output, metrics=METRICS)
    return output
