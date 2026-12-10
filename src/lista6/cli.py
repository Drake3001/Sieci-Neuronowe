"""Data preparation, training, evaluation and generation commands for lista6."""

import json
from pathlib import Path

import fire

from .data.prepare import DEFAULT_COUNTRIES


def export_names(countries=DEFAULT_COUNTRIES, output_dir='data/names_dataset'):
    """Write one CSV of packaged first names per requested country."""
    from .data.export_names import export_names as write_country_csvs

    try:
        counts = write_country_csvs(output_dir, countries=countries)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(counts, indent=2))


def prepare(raw_dir, countries=DEFAULT_COUNTRIES, max_name_length=16, seed=42,
            output_dir=None):
    """Prepare local raw CSVs; output_dir is the parent for a new run directory."""
    from .data.prepare import prepare_data

    try:
        result = prepare_data(raw_dir, countries=countries, max_name_length=max_name_length,
                              seed=seed, output_dir=output_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Dane: {result}')


def inspect(data_dir, batch_size=64):
    """Show saved statistics, an encoded name and one training batch."""
    from .data import create_loaders

    try:
        loaders, manifest = create_loaders(data_dir, batch_size=batch_size)
        batch = next(iter(loaders['train']))
        dataset = loaders['train'].dataset
        example = dataset[0]
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps({
        'config': manifest['config'], 'split_sizes': manifest['split_sizes'],
        'statistics': manifest['statistics'],
        'example': {'name': dataset.names[0],
                    **{key: value.tolist() for key, value in example.items()}},
        'batch': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                  for key, value in batch.items()},
    }, ensure_ascii=False, indent=2))


def train(data_dir, *, config=None, device='auto', seed=42, output_dir='results/lista6'):
    """Train the baseline or the named variants in a JSON configuration file."""
    from .training import train_models

    try:
        models = {'baseline': {}} if config is None else json.loads(Path(config).read_text(encoding='utf-8'))
        result = train_models(models, data_dir=data_dir, device=device, seed=seed, output_dir=output_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {result}')


def plots(run_dir, *, output_dir=None):
    """Plot training and validation metrics for a saved training run."""
    from .training.plots import plot_training_run

    try:
        result = plot_training_run(run_dir, output_dir=output_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wykresy: {result}')


def test(data_dir, *checkpoints, device='auto', batch_size=64, output_dir='results/lista6/test'):
    """Evaluate checkpoint paths on the test split and save prediction tables."""
    from .evaluation import evaluate_checkpoints

    try:
        result = evaluate_checkpoints(checkpoints, data_dir=data_dir, device=device,
                                      batch_size=batch_size, output_dir=output_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {result}')


def analyze(predictions_path):
    """Rebuild evaluation tables beside a saved predictions.csv."""
    from .evaluation import analyze_predictions

    try:
        analyze_predictions(predictions_path)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {Path(predictions_path).resolve().parent}')


def test_plots(run_dir, *, output_dir=None, confusion_model=None):
    """Plot a test run from its saved CSV tables."""
    from .evaluation.plots import plot_test_run

    try:
        result = plot_test_run(run_dir, output_dir=output_dir, confusion_model=confusion_model)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wykresy: {result}')


def diagnose(checkpoint_test_dir):
    """Analyze the saved next-token predictions of an evaluated checkpoint."""
    from .evaluation.diagnostics import diagnose_checkpoint

    try:
        result = diagnose_checkpoint(checkpoint_test_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Diagnostyka: {result}')


def generate(checkpoint, *, temperature=1.0, top_k=None, count=10, seed=42, device='auto'):
    """Sample names from a checkpoint and print one per line."""
    from .generation import generate_names

    try:
        names = generate_names(checkpoint, temperature=temperature, top_k=top_k,
                               count=count, seed=seed, device=device)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    print('\n'.join(names))


def dpo(data_dir, checkpoint, *, country='PL', probabilities=(0.60, 0.75, 0.90),
        epochs=5, beta=0.1, learning_rate=1e-4, batch_size=64, seed=42, device='auto',
        output_dir='results/lista6/dpo', pair_sizes=None, max_steps=None, eval_every_steps=None,
        max_validation_perplexity_increase=None, generation_count=None):
    """Fine-tune a name model on preference pairs grouped by country."""
    from .training.dpo import train_dpo

    try:
        result = train_dpo(data_dir, checkpoint, country=country, probabilities=probabilities,
                           epochs=epochs, beta=beta, learning_rate=learning_rate, batch_size=batch_size,
                           seed=seed, device=device, output_dir=output_dir, pair_sizes=pair_sizes,
                           max_steps=max_steps, eval_every_steps=eval_every_steps,
                           max_validation_perplexity_increase=max_validation_perplexity_increase,
                           generation_count=generation_count)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {result}')


def dpo_plots(run_dir):
    """Rebuild DPO plots from saved histories."""
    from .training.dpo_plots import plot_dpo_run

    try:
        result = plot_dpo_run(run_dir)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wykresy: {result}')


def dpo_pairs(data_dir, checkpoint, pairs_path, *, epochs=10, beta=0.1, learning_rate=1e-4,
              batch_size=4, seed=42, device='auto', output_dir='results/lista6/dpo-pairs'):
    """Fine-tune a name model on hand-selected pairs of generated names."""
    from .training.dpo_pairs import train_dpo_pairs

    try:
        result = train_dpo_pairs(data_dir, checkpoint, pairs_path, epochs=epochs, beta=beta,
                                 learning_rate=learning_rate, batch_size=batch_size, seed=seed,
                                 device=device, output_dir=output_dir)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {result}')


def main():
    fire.Fire({'export-names': export_names, 'prepare': prepare, 'inspect': inspect,
               'train': train, 'plots': plots, 'test': test, 'analyze': analyze,
               'test-plots': test_plots, 'diagnose': diagnose, 'generate': generate, 'dpo': dpo,
               'dpo-plots': dpo_plots, 'dpo-pairs': dpo_pairs})


if __name__ == '__main__':
    main()
