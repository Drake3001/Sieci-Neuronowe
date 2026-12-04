"""Declare regularization variants by changing one factor at a time."""

from collections import OrderedDict
from dataclasses import dataclass
import math
import re

import torch
from torch import nn

from lista5.architecture.config import VARIANTS as ARCHITECTURES


@dataclass(frozen=True)
class Regularization:
    dropout_p: float = 0.0
    weight_decay: float = 0.0
    batch_norm_roles: tuple[str, ...] = ()

    def __post_init__(self):
        if not 0 <= self.dropout_p < 1:
            raise ValueError('dropout_p must be in [0, 1)')
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError('weight_decay must be finite and nonnegative')
        if len(set(self.batch_norm_roles)) != len(self.batch_norm_roles):
            raise ValueError('batch_norm_roles must not contain duplicates')
        if sum(map(bool, (self.dropout_p, self.weight_decay, self.batch_norm_roles))) > 1:
            raise ValueError('A variant may change only one regularization technique')

    @property
    def group(self):
        if self.dropout_p:
            return 'dropout'
        if self.weight_decay:
            return 'weight_decay'
        if self.batch_norm_roles:
            return 'batch_norm'
        return 'baseline'

    def build_model(self, base_factory):
        model = base_factory()
        validate_roles(model, self)
        layers = OrderedDict()
        for role, layer in model.named_children():
            if role == 'classifier' and self.dropout_p:
                layers['dropout'] = nn.Dropout(p=self.dropout_p)
            layers[role] = layer
            if role in self.batch_norm_roles:
                layers[f'{role}_bn'] = nn.BatchNorm2d(layer.out_channels)
        return nn.Sequential(layers)

    def build_optimizer(self, parameters, *, lr):
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=self.weight_decay,
                                 **ADAMW_SETTINGS)


ADAMW_SETTINGS = {'betas': (0.9, 0.999), 'eps': 1e-8, 'amsgrad': False}


@dataclass(frozen=True)
class Trial:
    id: str
    label: str
    settings: Regularization


TRIALS: dict[str, tuple[Trial, ...]] = {
    'baseline': (Trial('baseline', 'CNN bez regularyzacji', Regularization()),),
    'dropout': (
        Trial('dropout_025', 'Dropout p=0.25', Regularization(dropout_p=0.25)),
        Trial('dropout_050', 'Dropout p=0.50', Regularization(dropout_p=0.50)),
    ),
    'weight_decay': (
        Trial('decay_001', 'Weight decay 0.01', Regularization(weight_decay=0.01)),
        Trial('decay_010', 'Weight decay 0.10', Regularization(weight_decay=0.10)),
    ),
    'batch_norm': (
        Trial('bn_final', 'BatchNorm po ostatniej konwolucji',
              Regularization(batch_norm_roles=('final',))),
        Trial('bn_all', 'BatchNorm po każdej konwolucji',
              Regularization(batch_norm_roles=('stem', 'middle', 'final'))),
    ),
}


def select_trials(group, model_id):
    if group not in TRIALS:
        raise ValueError(f"Podaj --group z jedną z wartości: {', '.join(TRIALS)}.")
    model = next((entry for entry in ARCHITECTURES if entry.id == model_id), None)
    if model is None:
        choices = ', '.join(entry.id for entry in ARCHITECTURES)
        raise ValueError(f'Podaj --model z jedną z wartości: {choices}.')
    trials = TRIALS[group]
    if not trials:
        raise ValueError(f'Brak wariantów grupy {group}. Dodaj je w lista5.regularization.config.')
    ids = {trial.id for trial in trials}
    if len(ids) != len(trials) or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', key) for key in ids):
        raise ValueError('Identyfikatory wariantów muszą być unikalne i zawierać litery, cyfry, _ lub -')
    if any(trial.settings.group != group for trial in trials):
        raise ValueError(f'Warianty grupy {group} muszą odpowiadać wyłącznie tej technice')
    return model, trials


def validate_roles(model, settings):
    layers = dict(model.named_children())
    for role in settings.batch_norm_roles:
        if not isinstance(layers.get(role), nn.Conv2d):
            raise ValueError(f'BatchNorm wymaga istniejącej konwolucji: {role}')
    if settings.dropout_p and not isinstance(layers.get('classifier'), nn.Linear):
        raise ValueError('Dropout wymaga końcowej warstwy liniowej classifier')
