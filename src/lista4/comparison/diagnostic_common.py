"""Shared inputs and numerical checks; experiment groups belong to each script."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import torch
from torch import nn

from lista3.experiments.config import InitializationConfig
from lista3.experiments.training import build_model
from lista3.nn import BCEWithLogits
from lista4.shared import NeuralNetwork
from lista4.shared.plot_export import save_individual_panels


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = str(ROOT / 'src/lista4/results/comparison/depth_seed_check/processed_data.npz')
TOLERANCES = {'float64': (1e-10, 1e-8), 'float32': (1e-6, 1e-5)}
COLORS = {'numpy': '#2463A5', 'torch': '#D76718', 'stable': '#25834A'}


@dataclass(frozen=True)
class DiagnosticConfig:
    name: str
    widths: tuple[int, ...] = (25, 25)
    hidden_std: float = .01
    output_std: float = .01
    torch_dtype: str = 'float64'
    shared_weights: bool = True
    seed: int = 0
    batch_size: int | None = None
    steps: int = 100
    learning_rate: float = .01


def load_data(data_path=DEFAULT_DATA):
    path = Path(data_path).resolve()
    if not path.is_file():
        raise ValueError(f'Brak cache danych: {path}. Wskaż --data-path z x_train i y_train.')
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data['x_train'], dtype=np.float64).T.copy()
        y = np.asarray(data['y_train'], dtype=np.float64).reshape(1, -1).copy()
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0 or y.shape != (1, x.shape[1]):
        raise ValueError('Oczekiwano x_train [próbki, cechy] oraz jednej etykiety na próbkę')
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Dane muszą być skończone, etykiety binarne')
    return x, y


def build_pair(config, feature_count):
    """No float32 round trip when constructing the shared float64 parameters."""
    numpy_model = build_model(feature_count, config.widths, config.seed,
                              initialization=InitializationConfig(
                                  std=config.hidden_std, output_std=config.output_std))
    dtype = {'float64': torch.float64, 'float32': torch.float32}[config.torch_dtype]
    widths = (feature_count, *config.widths, 1)
    parts = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        for i, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            parts.append(nn.Linear(inputs, outputs, dtype=dtype, device='cpu'))
            if i < len(widths) - 2:
                parts.append(nn.ReLU())
        torch_model = NeuralNetwork(nn.Sequential(*parts))
        with torch.no_grad():
            for i, (source, target) in enumerate(zip(numpy_model.layers, linear_layers(torch_model))):
                if config.shared_weights:
                    target.weight.copy_(torch.from_numpy(source.weights))
                    target.bias.copy_(torch.from_numpy(source.biases.reshape(-1)))
                else:
                    std = config.output_std if i == len(numpy_model.layers) - 1 else config.hidden_std
                    nn.init.normal_(target.weight, mean=0., std=std)
                    nn.init.zeros_(target.bias)
    return numpy_model, torch_model


def linear_layers(model):
    return [layer for layer in model.modules() if isinstance(layer, nn.Linear)]


def torch_inputs(model, x, y=None):
    dtype = next(model.parameters()).dtype
    tx = torch.as_tensor(x.T.copy(), dtype=dtype, device='cpu')
    ty = None if y is None else torch.as_tensor(y.T.copy(), dtype=dtype, device='cpu')
    return tx, ty


def forward_pair(numpy_model, torch_model, x):
    reference = numpy_model.forward(x)
    tx, _ = torch_inputs(torch_model, x)
    with torch.no_grad():
        candidate = torch_model(tx).numpy().T
    return reference, candidate


def backward_pair(numpy_model, torch_model, x, y):
    """NumPy averages in MLP.backward; torch loss uses reduction='mean'."""
    loss = BCEWithLogits()
    reference_logits = numpy_model.forward(x)
    reference_loss = loss.forward(reference_logits, y)
    numpy_model.backward(loss.backward())
    torch_model.zero_grad(set_to_none=True)
    tx, ty = torch_inputs(torch_model, x, y)
    candidate_logits = torch_model(tx)
    candidate_loss = nn.functional.binary_cross_entropy_with_logits(candidate_logits, ty)
    candidate_loss.backward()
    return reference_logits, candidate_logits.detach().numpy().T, reference_loss, candidate_loss.item()


def compare_arrays(reference, candidate, dtype='float64', *, expected=True):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise ValueError(f'Niezgodne kształty: {reference.shape} oraz {candidate.shape}')
    atol, rtol = TOLERANCES[dtype]
    finite = bool(np.isfinite(reference).all() and np.isfinite(candidate).all())
    if finite:
        difference = np.abs(reference - candidate)
        max_abs = float(difference.max())
        normalized = float((difference / (atol + rtol * np.abs(reference))).max())
    else:
        max_abs = normalized = float('inf')
    return {'max_abs_error': max_abs, 'max_normalized_error': normalized,
            'reference_norm': float(np.linalg.norm(reference)),
            'candidate_norm': float(np.linalg.norm(candidate)),
            'atol': atol, 'rtol': rtol, 'finite': finite, 'expected_agreement': expected,
            'status': ('nonfinite' if not finite else 'reference_only' if not expected
                       else 'pass' if normalized <= 1 else 'mismatch')}


def parameter_arrays(numpy_model, torch_model, *, gradients=False):
    """Biases are flattened, weights already have the same orientation."""
    for i, (source, target) in enumerate(zip(numpy_model.layers, linear_layers(torch_model)), 1):
        for kind in ('weight', 'bias'):
            name = 'weights' if kind == 'weight' else 'biases'
            reference = getattr(source, f'grad_{name}' if gradients else name)
            tensor = getattr(target, kind)
            candidate = tensor.grad if gradients else tensor
            if kind == 'bias':
                reference = reference.reshape(-1)
            yield i, kind, reference.copy(), candidate.detach().numpy().copy()


def start_run(script, output_dir=None):
    """Keep each run in a separate directory so earlier results are preserved."""
    base = (Path(output_dir).resolve() if output_dir is not None else
            ROOT / 'src/lista4/results/comparison/numerical_checks' / script)
    base.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=base))


def save_figure(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(directory / f'{name}.{extension}', dpi=300, bbox_inches='tight')
    save_individual_panels(fig, directory, name)
    plt.close(fig)


def plot_style():
    return plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                           'axes.spines.top': False, 'axes.spines.right': False,
                           'axes.grid': True, 'grid.alpha': .15, 'pdf.fonttype': 42})


def error_axis(ax, *, normalized=False):
    # Symlog retains exact zero; there is no epsilon added to measurements.
    if normalized:
        ax.axhline(1, color='#B22222', linestyle='--', linewidth=1, label='Granica tolerancji')
    values = np.concatenate([np.asarray(line.get_ydata(), dtype=float).reshape(-1)
                             for line in ax.lines]) if ax.lines else np.array([])
    positive = values[np.isfinite(values) & (values > 0)]
    if len(positive):
        low = int(np.floor(np.log10(positive.min())))
        high = int(np.floor(np.log10(positive.max())))
        ax.set_yscale('symlog', linthresh=10. ** low)
        exponents = np.unique(np.linspace(low, high, min(6, high - low + 1)).round().astype(int))
        ax.yaxis.set_major_locator(FixedLocator([0., *[10. ** power for power in exponents]]))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda value, _: '0' if value == 0 else f'$10^{{{int(round(np.log10(value)))}}}$'))
        ax.set_ylim(0, float(positive.max()) * 3)
    else:
        ax.set_ylim(-1, 1)
        ax.yaxis.set_major_locator(FixedLocator([0]))
        ax.text(.5, .85, 'Wszystkie wartości = 0', transform=ax.transAxes, ha='center', fontsize=8)


def finish_run(output, rows):
    table = pd.DataFrame(rows)
    table.to_csv(output / 'summary.csv', index=False)
    print(f'Wyniki: {output}\nStatusy: {table.status.value_counts().to_dict()}')
    return output
