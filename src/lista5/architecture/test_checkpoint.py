"""Evaluate an explicitly selected checkpoint on the official CIFAR-10 test split."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from lista4.shared.evaluate import evaluate_with_predictions
from lista5.data import load_cifar
from lista5.training import build_model, resolve_device
from .report import save_figure
from .run import new_output


def evaluate_checkpoint(checkpoint_path, variants, *, data_dir=None, device='auto',
                        output_dir=None):
    checkpoint_path = Path(checkpoint_path).resolve()
    device = resolve_device(device)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    variant = next((entry for entry in variants if entry.id == checkpoint['variant_id']), None)
    if variant is None:
        raise ValueError(f"Brak deklaracji wariantu {checkpoint['variant_id']}")
    model = build_model(variant.build, checkpoint['seed'], device)
    model.load_state_dict(checkpoint['state_dict'])
    data = load_cifar(data_dir or checkpoint['data_dir'], train=False)
    classes = checkpoint['classes']
    if list(data.classes) != classes:
        raise ValueError('Nieoczekiwane klasy w zbiorze testowym')
    loader = DataLoader(data, batch_size=checkpoint['training']['batch_size'])
    metrics, targets, predictions = evaluate_with_predictions(
        model, loader, nn.CrossEntropyLoss(), task='multiclass')
    matrix = confusion_matrix(targets, predictions, labels=range(len(classes)))

    output = new_output(output_dir or checkpoint_path.parent / 'test')
    pd.DataFrame([dict(split='test', variant_id=variant.id, seed=checkpoint['seed'],
                       epoch=checkpoint['epoch'], checkpoint=str(checkpoint_path),
                       **asdict(metrics))]).to_csv(output / 'metrics.csv', index=False)
    pd.DataFrame(matrix, index=pd.Index(classes, name='actual'), columns=classes).to_csv(
        output / 'confusion_matrix.csv')
    display = ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        cmap='Blues', xticks_rotation=45, colorbar=False)
    display.figure_.set_size_inches(8, 7)
    display.ax_.set(title='CIFAR-10 — macierz pomyłek', xlabel='Klasa przewidziana',
                    ylabel='Klasa rzeczywista')
    save_figure(display.figure_, output / 'confusion_matrix')
    return output
