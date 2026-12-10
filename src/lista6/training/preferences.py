"""Reconstruct country membership and build matched preference pairs."""

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from ..data.prepare import read_country_rows, source_digest
from ..data.tokenizer import normalize_name


PAIR_GROUPS = ('country_only', 'other')
PAIR_COLUMNS = ('country_name', 'other_name', 'chosen', 'rejected')


def country_groups(datasets, manifest, country):
    """Return one country group per saved name in each split, in dataset order."""
    countries = set(manifest['config']['countries'])
    if country not in countries:
        raise ValueError(f'Country {country!r} is not in the dataset manifest')

    names = {name for dataset in datasets.values() for name in dataset.names}
    memberships = defaultdict(set)
    for source in manifest['sources']:
        path = Path(source['path'])
        if source_digest(path) != source['sha256']:
            raise ValueError(f'{path}: source SHA-256 does not match the dataset manifest')
        for row in read_country_rows(path):
            if row is None:
                continue
            first_name, code = row
            if code in countries:
                name = normalize_name(first_name)
                if name in names:
                    memberships[name].add(code)

    if missing := names - memberships.keys():
        raise ValueError(f'Missing source countries for {len(missing)} saved names, including {min(missing)!r}')

    groups = {}
    for name, codes in memberships.items():
        if codes == {country}:
            groups[name] = 'country_only'
        elif country in codes:
            groups[name] = 'shared'
        else:
            groups[name] = 'other'
    return {split: [groups[name] for name in dataset.names] for split, dataset in datasets.items()}


def match_pairs(dataset, groups, rng):
    """Build randomly matched equal-length pairs without reusing names."""
    buckets = {group: defaultdict(list) for group in PAIR_GROUPS}
    for name, group in zip(dataset.names, groups, strict=True):
        if group in buckets:
            buckets[group][len(name)].append(name)

    pairs = []
    country_only, other = (buckets[group] for group in PAIR_GROUPS)
    for length in sorted(country_only.keys() & other.keys()):
        count = min(len(country_only[length]), len(other[length]))
        pairs.extend(zip(rng.sample(country_only[length], count), rng.sample(other[length], count),
                         strict=True))
    rng.shuffle(pairs)
    return pairs


def prefer_country_count(probability, pair_count):
    count = Decimal(str(probability)) * pair_count
    return int(count.to_integral_value(rounding=ROUND_HALF_UP))


def pair_rows(pairs, country_wins):
    for index, (country_name, other_name) in enumerate(pairs):
        chosen, rejected = (country_name, other_name) if index < country_wins else (other_name, country_name)
        yield dict(zip(PAIR_COLUMNS, (country_name, other_name, chosen, rejected), strict=True))
