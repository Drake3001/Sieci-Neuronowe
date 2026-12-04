"""A reproducible MLP baseline for CIFAR-10 using the shared training helpers."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from ..shared import NeuralNetwork, evaluate, train_one_epoch


ROOT = Path(__file__).resolve().parents[3]
NORMALIZATION = {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]}


def cifar_transform():
    return v2.Compose([
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(**NORMALIZATION),
    ])


def fetch_data(data_dir):
    transform = cifar_transform()
    train = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=transform)
    return train, test


def split_training_data(dataset, seed):
    indices = np.arange(len(dataset))
    train, validation = train_test_split(
        indices, test_size=0.1, stratify=dataset.targets, random_state=seed)
    return Subset(dataset, train.tolist()), Subset(dataset, validation.tolist())


def build_model():
    return NeuralNetwork(nn.Sequential(
        nn.Linear(3072, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, 10),
    ), flatten=nn.Flatten())


def predict_classes(model, loader):
    device = next(model.parameters()).device
    targets, predictions = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            predictions.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return targets, predictions


def save_plots(history, matrix, classes, output):
    for metric, ylabel in [('loss', 'Cross-entropy'), ('accuracy', 'Accuracy'),
                           ('f1_score_avg', 'F1-score (macro)')]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for split, label in [('train', 'Trening'), ('validation', 'Walidacja')]:
            ax.plot(history.epoch, history[f'{split}_{metric}'], label=label)
        ax.set(xlabel='Epoka', ylabel=ylabel, title=f'CIFAR-10 — MLP: {ylabel}')
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'{metric}.{extension}', dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=ax, cmap='Blues', xticks_rotation=45, colorbar=False)
    ax.set(title='CIFAR-10 — macierz pomyłek na zbiorze testowym',
           xlabel='Klasa przewidziana', ylabel='Klasa rzeczywista')
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'confusion_matrix.{extension}', dpi=300)
    plt.close(fig)


def main(epochs: int = 20, batch_size: int = 128, learning_rate: float = .001,
         seed: int = 0, device: str = 'auto', data_dir: str | None = None,
         output_dir: str | None = None):
    """Train on train/validation splits; evaluate the selected model on test once."""
    if epochs < 1 or batch_size < 1 or seed < 0:
        raise ValueError('epochs and batch_size must be positive; seed must be nonnegative')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive and finite')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    if str(device).startswith('cuda'):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    training_data, test_data = fetch_data(data_dir or ROOT / 'data/CIFAR10')
    train_data, validation_data = split_training_data(training_data, seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), num_workers=0)
    train_eval_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    base = Path(output_dir) if output_dir is not None else ROOT / 'src/lista4/results/baseline'
    base.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=base)).resolve()
    config = {'epochs': epochs, 'batch_size': batch_size, 'learning_rate': learning_rate,
              'seed': seed, 'device': str(device), 'widths': [3072, 512, 256, 10],
              'normalization': NORMALIZATION, 'scale_to_unit_interval': True,
              'optimizer': 'Adam', 'validation_fraction': 0.1,
              'data_dir': str(Path(data_dir or ROOT / 'data/CIFAR10').resolve())}
    history, best_loss, best_epoch = [], float('inf'), 0
    for epoch in range(epochs + 1):
        batch_loss = None
        if epoch:
            batch_loss = train_one_epoch(train_loader, model, loss_fn, optimizer)
        train_metrics = evaluate(model, train_eval_loader, loss_fn, task='multiclass')
        validation = evaluate(model, validation_loader, loss_fn, task='multiclass')
        if not math.isfinite(train_metrics.loss) or not math.isfinite(validation.loss):
            raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
        history.append({'epoch': epoch, 'mean_batch_loss': batch_loss,
                        'train_loss': train_metrics.loss, 'train_accuracy': train_metrics.accuracy,
                        'validation_loss': validation.loss, 'validation_accuracy': validation.accuracy,
                        'train_f1_score_avg': train_metrics.f1,
                        'validation_f1_score_avg': validation.f1})
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
        if validation.loss < best_loss:
            best_loss, best_epoch = validation.loss, epoch
            torch.save({'state_dict': model.state_dict(), 'config': config,
                        'classes': list(training_data.classes), 'epoch': epoch,
                        'validation_loss': best_loss}, output / 'best_model.pt')
        print(f'Epoka {epoch}/{epochs}: train_loss={train_metrics.loss:.4f}, '
              f'val_loss={validation.loss:.4f}, val_accuracy={validation.accuracy:.4f}', flush=True)

    checkpoint = torch.load(output / 'best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    test_metrics = evaluate(model, test_loader, loss_fn, task='multiclass')
    pd.DataFrame([{'split': 'test', 'best_epoch': best_epoch, **asdict(test_metrics)}]).to_csv(
        output / 'metrics.csv', index=False)
    targets, predictions = predict_classes(model, test_loader)
    classes = list(training_data.classes)
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(classes))))
    pd.DataFrame(matrix, index=pd.Index(classes, name='actual'), columns=classes).to_csv(
        output / 'confusion_matrix.csv')
    save_plots(pd.DataFrame(history), matrix, classes, output)
    print(f'Najlepsza epoka: {best_epoch}; test accuracy={test_metrics.accuracy:.4f}; '
          f'test macro F1={test_metrics.f1:.4f}\nWyniki: {output}')
    return output


if __name__ == '__main__':
    import fire
    fire.Fire(main)
