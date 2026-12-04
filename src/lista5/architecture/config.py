"""CNN variants, comparison groups and shared training settings."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import math
import re

from torch import nn

from .models import build_cnn


@dataclass(frozen=True)
class Variant:
    id: str
    label: str
    build: Callable[[], nn.Sequential]


@dataclass(frozen=True)
class Group:
    id: str
    factor: str
    variants: tuple[str, ...]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 0.001
    seeds: tuple[int, ...] = (0,)
    split_seed: int = 0
    device: str = 'auto'

    def __post_init__(self):
        for name in ('epochs', 'batch_size'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('learning_rate must be positive and finite')
        if type(self.split_seed) is not int or not 0 <= self.split_seed < 2**32:
            raise ValueError('split_seed must be an unsigned 32-bit integer')
        if (not self.seeds or any(type(seed) is not int or not 0 <= seed < 2**64
                                  for seed in self.seeds)
                or len(set(self.seeds)) != len(self.seeds)):
            raise ValueError('seeds must contain distinct unsigned 64-bit integers')


def validate_declarations(variants, groups):
    for declarations in (variants, groups):
        ids = [item.id for item in declarations]
        if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', identifier) for identifier in ids):
            raise ValueError('Variant and group IDs may use letters, digits, _ and -')
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate IDs in declarations')
    known = {item.id for item in variants}
    for group in groups:
        if (not group.variants or len(set(group.variants)) != len(group.variants)
                or not set(group.variants) <= known):
            raise ValueError(f'Group {group.id} must reference distinct existing variants')


VARIANTS = (
    Variant('cnn_baseline', 'CNN 32–32–64, 3×3', build_cnn),
    Variant('channels_16', 'Kanały 16–16–32', partial(build_cnn, width=16)),
    Variant('channels_48', 'Kanały 48–48–96', partial(build_cnn, width=48)),
    Variant('depth_1', '1 konwolucja', partial(build_cnn, depth=1)),
    Variant('depth_2', '2 konwolucje', partial(build_cnn, depth=2)),
    Variant('depth_4', '4 konwolucje', partial(build_cnn, depth=4)),
    Variant('depth_5', '5 konwolucji', partial(build_cnn, depth=5)),
    Variant('kernel_1', 'Filtry 1×1', partial(build_cnn, kernel_size=1)),
    Variant('kernel_5', 'Filtry 5×5', partial(build_cnn, kernel_size=5)),
)

GROUPS = (
    Group('baseline', 'Baseline CNN', ('cnn_baseline',)),
    Group('channels', 'Liczba kanałów', ('channels_16', 'channels_48')),
    Group('depth', 'Liczba konwolucji', ('depth_1', 'depth_5')),
    Group('kernels', 'Rozmiar filtra', ('kernel_1', 'kernel_5')),
)


def select_group(group_id):
    group = next((entry for entry in GROUPS if entry.id == group_id), None)
    if group is None:
        choices = ', '.join(entry.id for entry in GROUPS)
        raise ValueError(f'Podaj --group z jedną z wartości: {choices}.')
    by_id = {variant.id: variant for variant in VARIANTS}
    return tuple(by_id[variant_id] for variant_id in group.variants), group
