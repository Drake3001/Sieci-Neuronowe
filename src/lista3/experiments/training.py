"""Train MLP and lista2 logistic regression with shared evaluation rules."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lista2.reg_log import cost, predict, run_reg_log, sigmoid
from lista3.nn import BCEWithLogits, Identity, Layer, MLP, Relu

from .config import ExperimentConfig
from .data import PreparedData


LEARNING_RATE = 0.01
INITIALIZATION_STD = 0.01


def build_model(feature_count: int, hidden_widths: tuple[int, ...], seed: int = 0) -> MLP:
    rng = np.random.default_rng(seed)
    widths = (feature_count, *hidden_widths, 1)
    return MLP([
        Layer(output_count, input_count,
              rng.normal(0, INITIALIZATION_STD, (output_count, input_count)),
              np.zeros((output_count, 1)),
              Identity() if index == len(widths) - 2 else Relu())
        for index, (input_count, output_count) in enumerate(zip(widths, widths[1:]))
    ])


def _require_finite(*values):
    if any(not np.isfinite(value).all() for value in values):
        raise FloatingPointError("Non-finite parameters, predictions, or loss")


def evaluate(probabilities: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    _require_finite(probabilities)
    predictions = probabilities.ravel() >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets.ravel(), predictions, average="binary", zero_division=0,
    )
    return {
        "evaluation_loss": float(np.mean(cost(probabilities, targets))),
        "accuracy": accuracy_score(targets.ravel(), predictions),
        "precision": precision, "recall": recall, "f1": f1,
    }


def train_experiment(
    config: ExperimentConfig, data: PreparedData, *, epoch_count: int,
    seed: int, metric_interval: int = 10,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return summary, checkpoint metrics, and loss for every finite epoch.

    Numerical failures stop only this run. A failed run has no final test scores;
    its finite partial histories remain available for diagnosis.
    """
    x_train, x_test, y_train, y_test = data
    feature_count = x_train.shape[0]
    loss_rows, metric_rows = [], []
    attempted_epoch = 0
    status, error = "completed", ""

    def checkpoint(epoch):
        return epoch % metric_interval == 0 or epoch == epoch_count

    def record(epoch, training_loss, test_probabilities):
        _require_finite(training_loss)
        loss_rows.append({"epoch": epoch, "training_loss": training_loss})
        if checkpoint(epoch):
            metrics = evaluate(test_probabilities(), y_test)
            metric_rows.append({"epoch": epoch, "training_loss": training_loss, **metrics})

    widths = (feature_count, *config.hidden_widths, 1)
    parameter_count = sum((inputs + 1) * outputs
                          for inputs, outputs in zip(widths, widths[1:]))
    started = perf_counter()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if config.model_type == "mlp":
                model = build_model(feature_count, config.hidden_widths, seed)
                loss = BCEWithLogits()

                def test_probabilities():
                    logits = model.forward(x_test)
                    _require_finite(logits)
                    return sigmoid(logits)

                for epoch in range(epoch_count + 1):
                    attempted_epoch = epoch
                    for layer in model.layers:
                        _require_finite(layer.weights, layer.biases)
                    logits = model.forward(x_train)
                    _require_finite(logits)
                    training_loss = loss.forward(logits, y_train)
                    gradient = loss.backward()
                    record(epoch, training_loss, test_probabilities)
                    if epoch < epoch_count:
                        attempted_epoch = epoch + 1
                        if checkpoint(epoch):
                            # Test evaluation replaces the layer caches. Restore
                            # training caches before using the saved loss gradient.
                            model.forward(x_train)
                        model.backward(gradient)
                        model.step(LEARNING_RATE)
            else:
                rng = np.random.default_rng(seed)
                initial_weights = rng.normal(0, INITIALIZATION_STD, feature_count)

                def record_epoch(epoch, weights, bias, training_loss):
                    nonlocal attempted_epoch
                    attempted_epoch = epoch
                    _require_finite(weights, bias)
                    # Check logits before sigmoid can conceal infinite values.
                    _require_finite(weights @ x_train + bias)

                    def test_probabilities():
                        _require_finite(weights @ x_test + bias)
                        return predict(weights, x_test, bias).reshape(1, -1)

                    record(epoch, training_loss, test_probabilities)
                    attempted_epoch = epoch + 1

                run_reg_log(
                    pd.DataFrame(x_train.T), pd.DataFrame(y_train.ravel()),
                    epoch_count, LEARNING_RATE, initial_weights, 0.0,
                    epoch_callback=record_epoch,
                )
    except FloatingPointError as exc:
        status, error = "failed", str(exc)

    metric_columns = ["epoch", "training_loss", "evaluation_loss", "accuracy",
                      "precision", "recall", "f1"]
    history = pd.DataFrame(metric_rows, columns=metric_columns)
    losses = pd.DataFrame(loss_rows, columns=["epoch", "training_loss"])
    final_metrics = {key: np.nan for key in metric_columns[2:]}
    if status == "completed":
        final_metrics.update({key: metric_rows[-1][key] for key in final_metrics})
    summary = {
        "run_name": config.label, "model_type": config.model_type,
        "hidden_widths": json.dumps(config.hidden_widths),
        "hidden_layers": len(config.hidden_widths), "normalized": config.normalized,
        "feature_count": feature_count, "parameter_count": parameter_count,
        "train_samples": x_train.shape[1], "test_samples": x_test.shape[1],
        "seed": seed, "split_seed": 42, "initialization_std": INITIALIZATION_STD,
        "initial_bias": 0.0, "learning_rate": LEARNING_RATE,
        "batch_size": x_train.shape[1], "metric_interval": metric_interval,
        "requested_epochs": epoch_count,
        "completed_epochs": loss_rows[-1]["epoch"] if loss_rows else 0,
        "initial_training_loss": loss_rows[0]["training_loss"] if loss_rows else np.nan,
        "final_training_loss": loss_rows[-1]["training_loss"] if loss_rows else np.nan,
        "training_seconds": perf_counter() - started,
        "status": status, "error": error,
        "failed_epoch": attempted_epoch if status == "failed" else None,
        **final_metrics,
    }
    return summary, history, losses
