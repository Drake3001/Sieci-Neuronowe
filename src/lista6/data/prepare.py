"""Streaming import of the full names-dataset CSV export."""

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile

from .tokenizer import NORMALIZATION_VERSION, VOCAB, normalize_name

DEFAULT_COUNTRIES = ('PL', 'DE', 'GB', 'FR', 'ES')
# Country codes published by names-dataset, rather than arbitrary ISO codes.
SUPPORTED_COUNTRIES = frozenset('''AE AF AL AO AR AT AZ BD BE BF BG BH BI BN BO BR BW
CA CH CL CM CN CO CR CY CZ DE DJ DK DZ EC EE EG ES ET FI FJ FR GB GE GH GR GT HK HN
HR HT HU ID IE IL IN IQ IR IS IT JM JO JP KH KR KW KZ LB LT LU LY MA MD MO MT MU MV
MX MY NA NG NL NO OM PA PE PH PL PR PS PT QA RS RU SA SD SE SG SI SV SY TM TN TR TW
US UY YE ZA'''.split())
HEADER = ('first_name', 'last_name', 'gender', 'country_code')
SPLITS = ('train', 'validation', 'test')


def parse_countries(countries) -> tuple[str, ...]:
    values = countries.split(',') if isinstance(countries, str) else countries
    if not isinstance(values, (tuple, list, set, frozenset)):
        raise ValueError('countries must be comma-separated codes or a list of codes')
    result = tuple(sorted({str(value).strip().upper() for value in values}))
    if not result or set(result) - SUPPORTED_COUNTRIES:
        raise ValueError(f'Unsupported country selection: {result}')
    return result


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_country_rows(path: Path):
    """Yield (first name, country code) records, with None for a blank row."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        first_record = True
        try:
            for row in reader:
                line = reader.line_num
                if not row:
                    yield None
                    continue
                if first_record and tuple(value.strip().lower() for value in row) == HEADER:
                    first_record = False
                    continue
                first_record = False
                if len(row) != 4:
                    raise ValueError(f'{path}:{line}: expected 4 CSV columns, got {len(row)}')
                code = row[3].strip().upper()
                if code not in SUPPORTED_COUNTRIES:
                    raise ValueError(f'{path}:{line}: unsupported country code {code!r}')
                yield row[0], code
        except (csv.Error, UnicodeError) as exc:
            raise ValueError(f'{path}: invalid CSV/UTF-8 near line {reader.line_num}: {exc}') from exc


def source_digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare_data(raw_dir, *, countries=DEFAULT_COUNTRIES, max_name_length=16,
                 seed=42, output_dir=None) -> Path:
    """Import all CSVs recursively and publish a new, complete processed directory."""
    countries = parse_countries(countries)
    if type(max_name_length) is not int or max_name_length < 1:
        raise ValueError('max_name_length must be a positive integer')
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an integer in [0, 2**64)')
    root = Path(raw_dir).resolve()
    if not root.is_dir():
        raise ValueError(f'Raw data directory does not exist: {root}')
    files = sorted(path for path in root.rglob('*')
                   if path.is_file() and path.suffix.lower() == '.csv')
    if not files:
        raise ValueError(f'No CSV files found in {root}')

    names = set()
    country_fields = ('selected_rows', 'accepted_rows', 'rejected_empty',
                      'rejected_characters', 'rejected_length')
    counts = Counter(dict.fromkeys((*country_fields, 'rows_read', 'blank_rows',
                                    'outside_selected_countries', 'duplicates_removed'), 0))
    per_country = {code: Counter(dict.fromkeys(country_fields, 0)) for code in countries}
    sources = []
    for path in files:
        file_counts = Counter()
        for row in read_country_rows(path):
            if row is None:
                counts['blank_rows'] += 1
                file_counts['blank_rows'] += 1
                continue
            first_name, code = row
            counts['rows_read'] += 1
            file_counts['rows_read'] += 1
            if code not in per_country:
                counts['outside_selected_countries'] += 1
                continue
            local = per_country[code]
            local['selected_rows'] += 1
            counts['selected_rows'] += 1
            name = normalize_name(first_name)
            if not name:
                reason = 'rejected_empty'
            elif not re.fullmatch('[a-z]+', name):
                reason = 'rejected_characters'
            elif len(name) > max_name_length:
                reason = 'rejected_length'
            else:
                reason = 'accepted_rows'
            counts[reason] += 1
            local[reason] += 1
            if reason == 'accepted_rows':
                if name in names:
                    counts['duplicates_removed'] += 1
                names.add(name)
        sources.append({'path': str(path), 'sha256': source_digest(path), **dict(file_counts)})

    missing = [code for code, values in per_country.items() if not values['selected_rows']]
    if missing:
        raise ValueError(f'No input records for selected countries: {", ".join(missing)}')
    ordered = sorted(names)
    random.Random(seed).shuffle(ordered)
    train_end = 8 * len(ordered) // 10
    validation_end = train_end + len(ordered) // 10
    splits = dict(zip(SPLITS, (ordered[:train_end], ordered[train_end:validation_end],
                               ordered[validation_end:])))
    if any(not values for values in splits.values()):
        raise ValueError(f'Too few unique valid names for nonempty 80/10/10 splits: {len(names)}')
    manifest = {
        'format_version': 1,
        'normalization_version': NORMALIZATION_VERSION,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'config': {'countries': list(countries), 'max_name_length': max_name_length,
                   'sequence_length': max_name_length + 1, 'seed': seed,
                   'split_ratios': [0.8, 0.1, 0.1]},
        'sources': sources,
        'statistics': {**dict(counts), 'unique_names': len(names),
                       'length_histogram': dict(sorted(Counter(map(len, names)).items())),
                       'per_country': {code: dict(values) for code, values in per_country.items()}},
        'split_sizes': {key: len(values) for key, values in splits.items()},
    }
    parent = Path(output_dir) if output_dir is not None else Path('data/lista6/processed')
    parent.mkdir(parents=True, exist_ok=True)
    # Build in a temporary directory, then rename: consumers never see a partial run.
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=parent) as temporary:
        staging = Path(temporary)
        for split, values in splits.items():
            (staging / f'{split}.txt').write_text('\n'.join(values) + '\n', encoding='utf-8')
        write_json(staging / 'vocab.json', VOCAB)
        write_json(staging / 'manifest.json', manifest)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        destination = parent / f'{stamp}-{staging.name.removeprefix(".prepare-")}'
        staging.rename(destination)
    return destination
