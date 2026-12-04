from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

import torch
from torch import nn
from torch.utils.data import DataLoader
from dataclasses import dataclass


@dataclass
class MetricObject:
    loss: float = 0.0
    accuracy: float = 0.0
    f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0


def evaluate(model: nn.Module, dataloader: DataLoader, loss_fn: nn.Module,
             task: str = 'binary')->MetricObject:
    metrics, _, _ = evaluate_with_predictions(model, dataloader, loss_fn, task)
    return metrics


def evaluate_with_predictions(model: nn.Module, dataloader: DataLoader,
                              loss_fn: nn.Module, task: str = 'binary'
                              ) -> tuple[MetricObject, list[int], list[int]]:
    if task not in ('binary', 'multiclass'):
        raise ValueError("task must be 'binary' or 'multiclass'")
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    total_samples = 0
    device = next(model.parameters()).device


    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)

            predictions = (logits.argmax(dim=1) if task == 'multiclass'
                           else (logits >= 0).long().reshape(-1))

            all_preds.extend(predictions.cpu().tolist())
            all_labels.extend(y.reshape(-1).cpu().tolist())

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("dataloader must contain at least one batch")

    metric_options = {'average': 'binary', 'zero_division': 0}
    if task == 'multiclass':
        metric_options.update(average='macro', labels=list(range(logits.shape[1])))
    metrics = MetricObject(
        loss=total_loss/total_samples,
        accuracy=accuracy_score(all_labels, all_preds),
        f1=f1_score(all_labels, all_preds, **metric_options),
        precision=precision_score(all_labels, all_preds, **metric_options),
        recall=recall_score(all_labels, all_preds, **metric_options)
    )
    return metrics, all_labels, all_preds
