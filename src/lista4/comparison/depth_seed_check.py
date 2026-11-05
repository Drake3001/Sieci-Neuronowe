"""Repeat only the two-hidden-layer experiment; retain inputs and initial weights."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lista4.comparison.comparison import Config
from lista4.comparison.load_data import get_data_loaders, transform_data
from lista4.shared import evaluate, train_one_epoch


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'src/lista4/results/comparison/depth_seed_check'
EPOCHS = 10000
INTERVAL = 10


def main():
    """Run seeds 0, 1 and 2 for two hidden layers and plot against saved NumPy results."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    # Fetch and preprocess once; all seeds see exactly these tensors.
    train, test = transform_data()
    assert train.tensors[0].shape == (242, 25)
    assert test.tensors[0].shape == (61, 25)
    np.savez_compressed(OUTPUT / 'processed_data.npz',
                        x_train=train.tensors[0].numpy(), y_train=train.tensors[1].numpy(),
                        x_test=test.tensors[0].numpy(), y_test=test.tensors[1].numpy())

    original_table = pd.read_csv(ROOT / 'src/lista4/results/comparison/report/comparison.csv')
    reference = original_table.loc[(original_table.group == 'depth') &
                                   (original_table.name == 'depth_2')].iloc[0]
    source = Path(reference.numpy_source).with_name('history.csv')
    source_bytes = source.read_bytes()
    from io import BytesIO
    numpy_history = pd.read_csv(BytesIO(source_bytes))
    numpy_history = numpy_history.loc[numpy_history.run_id == reference.numpy_run_id].copy()
    numpy_history = numpy_history.rename(columns={'training_loss': 'train_loss',
                                                 'evaluation_loss': 'test_loss'})
    assert int(numpy_history.epoch.iloc[-1]) == EPOCHS
    numpy_history.to_csv(OUTPUT / 'numpy_seed_0.csv', index=False)

    histories = {'NumPy, seed 0 (zapisany)': numpy_history}
    records = []
    config_values = []
    for seed in (0, 1, 2):
        config = Config(name=f'depth_2_seed_{seed}', hidden_width=25, hidden_layer_count=2,
                        epoch_count=EPOCHS, model_seed=seed, device='cpu')
        model = config.build_net()
        np.savez_compressed(OUTPUT / f'initial_weights_seed_{seed}.npz',
                            **{name: value.detach().cpu().numpy()
                               for name, value in model.state_dict().items()})
        optimizer = config.optimizer(model.parameters(), lr=config.learning_rate)
        train_loader, test_loader = get_data_loaders(train, test, None, seed=seed)
        train_eval = DataLoader(train, batch_size=len(train), shuffle=False)
        rows = []

        def checkpoint(epoch, mean_batch_loss=None):
            metrics = asdict(evaluate(model, test_loader, config.loss))
            metrics['test_loss'] = metrics.pop('loss')
            metrics['train_loss'] = evaluate(model, train_eval, config.loss).loss
            rows.append({'epoch': epoch, 'mean_batch_loss': mean_batch_loss, **metrics})

        checkpoint(0)
        started = perf_counter()
        for epoch in range(1, EPOCHS + 1):
            loss = train_one_epoch(train_loader, model, config.loss, optimizer)
            if epoch % INTERVAL == 0:
                checkpoint(epoch, loss)
            if epoch % 2000 == 0:
                print(f'PyTorch seed={seed}: {epoch}/{EPOCHS}, loss={loss:.6f}', flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUTPUT / f'pytorch_seed_{seed}.csv', index=False)
        histories[f'PyTorch, seed {seed}'] = frame
        records.append({'implementation': 'PyTorch', 'seed': seed,
                        'elapsed_seconds_including_evaluation': perf_counter() - started})
        with torch.no_grad():
            logits = model(test.tensors[0]).reshape(-1)
            pd.DataFrame({'test_row': np.arange(len(test)), 'target': test.tensors[1].reshape(-1).numpy(),
                          'logit': logits.numpy(), 'probability': logits.sigmoid().numpy(),
                          'prediction': (logits >= 0).long().numpy()}).to_csv(
                              OUTPUT / f'predictions_seed_{seed}.csv', index=False)
        config_values.append({'seed': seed, 'device': config.device, 'widths': [25, 25],
                              'lr': config.learning_rate, 'optimizer': 'SGD, momentum=0',
                              'batch_size': len(train), 'epochs': EPOCHS,
                              'initialization': 'normal, std=0.01 for all layers; zero biases'})

    summaries = []
    for label, frame in histories.items():
        final = frame.iloc[-1]
        summary = {'run': label, **{metric: float(final[metric]) for metric in
                                   ('train_loss', 'test_loss', 'accuracy', 'precision', 'recall', 'f1')}}
        for threshold in (.6, .5):
            crossed = frame.loc[frame.train_loss < threshold, 'epoch']
            summary[f'first_epoch_train_loss_below_{threshold}'] = int(crossed.iloc[0]) if len(crossed) else None
        summaries.append(summary)
    pd.DataFrame(summaries).to_csv(OUTPUT / 'summary.csv', index=False)
    pd.DataFrame(records).to_csv(OUTPUT / 'runtime.csv', index=False)

    archived_torch = pd.read_csv(reference.torch_source)
    rerun = histories['PyTorch, seed 0']
    overlap = archived_torch.merge(rerun, on='epoch', suffixes=('_old', '_new'))
    reproducibility = {metric: float((overlap[f'{metric}_old'] - overlap[f'{metric}_new']).abs().max())
                       for metric in ('train_loss', 'test_loss', 'f1')}
    metadata = {'torch_version': torch.__version__, 'numpy_version': np.__version__,
                'python': platform.python_version(), 'torch_threads': torch.get_num_threads(),
                'dtype': 'float32', 'device': 'cpu', 'split_seed': 42,
                'configs': config_values, 'numpy_reference': str(source),
                'numpy_run_id': reference.numpy_run_id,
                'numpy_source_sha256': sha256(source_bytes).hexdigest(),
                'archived_torch_source': reference.torch_source,
                'seed_0_max_abs_difference_from_archived_torch': reproducibility}
    (OUTPUT / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    with plt.rc_context({'font.size': 10, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
        styles = [('#2463A5', '-'), ('#D76718', '--'), ('#25834A', '-.'), ('#8655AA', ':')]
        for (label, frame), (color, linestyle) in zip(histories.items(), styles):
            for ax, metric in zip(axes, ('train_loss', 'f1')):
                ax.plot(frame.epoch, frame[metric], label=label, color=color,
                        linestyle=linestyle, linewidth=1.8)
        axes[0].set_ylabel('Strata treningowa (BCE)')
        axes[0].set_ylim(bottom=0)
        axes[1].set_ylabel('F1 na teście')
        axes[1].set_ylim(-.025, 1.025)
        for ax in axes:
            ax.set_xlabel('Epoka')
            ax.grid(alpha=.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
                   bbox_to_anchor=(.5, .035))
        fig.suptitle('Dwie warstwy [25, 25] - wrażliwość na inicjalizację', fontweight='bold')
        fig.text(.5, .895, 'GD, lr=0.01, full-batch, std=0.01; trzy przebiegi PyTorch na CPU',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .17, 1, .86))
        for extension in ('png', 'pdf'):
            fig.savefig(OUTPUT / f'depth_2_seeds.{extension}', dpi=300, bbox_inches='tight')
        plt.close(fig)

    notes = '''# Dwie warstwy: kontrola seedów

Jeden zapisany przebieg NumPy (seed 0) oraz trzy nowe przebiegi PyTorch
(seedy 0, 1, 2). Ten sam seed pomiędzy bibliotekami nie oznacza tych samych wag.
Podział danych pozostaje stały (seed 42), standaryzacja jest dopasowana do treningu.
Architektura 25 -> 25 -> 25 -> 1, ReLU, normalne wagi std=0.01, biasy 0,
full-batch SGD bez momentum, lr=0.01, 10 000 epok, brak early stopping.
PyTorch: CPU, float32, jeden wątek; ustawienia czasu nie służą porównaniu wydajności.

`summary.csv` zawiera końcowe metryki i pierwszą zapisaną epokę ze stratą
treningową poniżej 0.6 i 0.5 (próbkowanie co 10 epok; progi nie zatrzymują treningu).
Brak przekroczenia progu jest pustą wartością, a nie epoką zero.
W `metadata.json` zapisano również odchylenie nowego seedu 0 od starego przebiegu.
Zachowano przetworzone dane, początkowe wagi i końcowe predykcje do dalszej kontroli.

Trzy seedy to kontrola wrażliwości, nie statystyczny dowód przewagi implementacji.
Przebieg zakończony na plateau oznacza brak nauczenia w danym budżecie,
a nie dowód, że sieć nigdy nie zacznie się uczyć.
'''
    (OUTPUT / 'README.md').write_text(notes, encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print('Seed 0 - max differences:', reproducibility, flush=True)
    print('Saved:', OUTPUT, flush=True)


if __name__ == '__main__':
    import fire
    fire.Fire(main)
