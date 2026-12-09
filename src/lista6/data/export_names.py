"""Export the packaged first-name index as one importer-compatible CSV per country."""

import csv
from contextlib import ExitStack
from pathlib import Path
import tempfile

from .prepare import DEFAULT_COUNTRIES, HEADER, parse_countries


def export_names(output_dir='data/names_dataset', *, countries=DEFAULT_COUNTRIES):
    countries = parse_countries(countries)
    try:
        from names_dataset import NameDataset
    except ModuleNotFoundError as exc:
        if exc.name != 'names_dataset':
            raise
        raise ValueError('Install the names-dataset extra: uv sync --extra names-dataset') from exc

    dataset = NameDataset(load_last_names=False)
    missing = set(countries) - set(dataset.get_country_codes(alpha_2=True, cache=True))
    if missing:
        raise ValueError(f'No first names in the package for: {", ".join(sorted(missing))}')

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(countries, 0)
    with tempfile.TemporaryDirectory(prefix='.export-', dir=destination) as temporary:
        staging = Path(temporary)
        with ExitStack() as stack:
            writers = {}
            for country in countries:
                stream = stack.enter_context(
                    (staging / country).open('w', encoding='utf-8', newline='')
                )
                writers[country] = csv.writer(stream)
                writers[country].writerow(HEADER)

            for name, metadata in dataset.first_names.items():
                for country in metadata['country'].keys() & writers.keys():
                    writers[country].writerow((name, '', '', country))
                    counts[country] += 1

        for country in countries:
            (staging / country).replace(destination / f'{country}.csv')

    return counts
