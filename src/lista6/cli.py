"""Offline preparation and inspection commands for lista6."""

import json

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


def main():
    fire.Fire({'export-names': export_names, 'prepare': prepare, 'inspect': inspect})


if __name__ == '__main__':
    main()
