"""CNNs with corresponding layers initialized independently."""

from collections import OrderedDict

import torch
from torch import nn


LAYER_ROLES = ('stem', 'middle', 'extra', 'final', 'classifier')


def build_cnn(width=32, depth=3, kernel_size=3):
    model_seed = torch.initial_seed()
    convolution_specs = [('stem', 3, width)]
    if depth >= 3:
        convolution_specs.append(('middle', width, width))
    if depth == 4:
        convolution_specs.append(('extra', width, width))
    convolution_specs.append(('final', width, 2 * width))

    layers = OrderedDict()
    for role, in_channels, out_channels in convolution_specs:
        layers[role] = nn.Conv2d(in_channels, out_channels, kernel_size,
                                 padding=(kernel_size - 1) // 2)
        layers[f'{role}_relu'] = nn.ReLU()
        if role in ('stem', 'final'):
            layers[f'{role}_pool'] = nn.MaxPool2d(2)
    layers['flatten'] = nn.Flatten()
    layers['classifier'] = nn.Linear(2 * width * 8 * 8, 10)

    for index, role in enumerate(LAYER_ROLES, start=1):
        if role not in layers:
            continue
        layer = layers[role]
        # Fixed offsets keep each role's random stream stable when layers are added.
        seed = (model_seed + index * 0x9E3779B97F4A7C15) % 2**64
        generator = torch.Generator().manual_seed(seed)
        if role == 'classifier':
            nn.init.xavier_uniform_(layer.weight, generator=generator)
        else:
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu', generator=generator)
        nn.init.zeros_(layer.bias)

    return nn.Sequential(layers)
