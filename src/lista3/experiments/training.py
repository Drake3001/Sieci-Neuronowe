"""Train MLP and lista2 logistic regression with shared evaluation rules."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lista2.reg_log import cost, predict, run_reg_log, sigmoid
from lista3.nn import Adam, BCEWithLogits, GradientDescent, Identity, Layer, MLP, Relu

from .config import ExperimentConfig, InitializationConfig
from .data import PreparedData


LEARNING_RATE = 0.01
INITIALIZATION_STD = 0.01


def initialization_stds(feature_count: int, hidden_widths: tuple[int, ...],
                        initialization: InitializationConfig) -> list[float]:
    widths = (feature_count, *hidden_widths, 1)
    stds = [float(np.sqrt(2 / inputs))
            if initialization.method == "he" and index < len(hidden_widths)
            else initialization.std
            for index, inputs in enumerate(widths[:-1])]
    if initialization.output_std is not None:
        stds[-1] = initialization.output_std
    return stds


def build_model(feature_count: int, hidden_widths: tuple[int, ...], seed: int = 0, *,
                initialization: InitializationConfig | None = None) -> MLP:
    initialization = initialization if initialization is not None else InitializationConfig()
    rng = np.random.default_rng(seed)
    widths = (feature_count, *hidden_widths, 1)
    stds = initialization_stds(feature_count, hidden_widths, initialization)
    return MLP([
        Layer(output_count, input_count,
              rng.normal(0, stds[index], (output_count, input_count)),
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
    sample_count = x_train.shape[1]
    if sample_count == 0:
        raise ValueError("Training data must contain samples")
    batch_size = min(config.batch_size or sample_count, sample_count)
    shuffle = config.shuffle and batch_size < sample_count
    updates_completed = 0
    loss_rows, metric_rows = [], []
    attempted_epoch = 0
    status, error = "completed", ""

    def checkpoint(epoch):
        return epoch % metric_interval == 0 or epoch == epoch_count

    def record(epoch, training_loss, test_probabilities):
        _require_finite(training_loss)
        observation = {"epoch": epoch, "training_loss": training_loss,
                       "updates_completed": updates_completed}
        loss_rows.append(observation)
        if checkpoint(epoch):
            metrics = evaluate(test_probabilities(), y_test)
            metric_rows.append({**observation, **metrics})

    widths = (feature_count, *config.hidden_widths, 1)
    parameter_count = sum((inputs + 1) * outputs
                          for inputs, outputs in zip(widths, widths[1:]))
    started = perf_counter()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if config.model_type == "mlp":
                model = build_model(feature_count, config.hidden_widths, seed,
                                    initialization=config.initialization)
                loss = BCEWithLogits()
                settings = config.optimizer
                optimizer = (Adam(beta1=settings.beta1, beta2=settings.beta2,
                                  epsilon=settings.epsilon)
                             if settings.method == "adam" else GradientDescent())
                # A separate generator leaves initialization unchanged and gives
                # every architecture the same sample order for a given seed.
                batch_rng = np.random.default_rng(seed)

                def require_finite_parameters():
                    for layer in model.layers:
                        _require_finite(layer.weights, layer.biases)

                def test_probabilities():
                    logits = model.forward(x_test)
                    _require_finite(logits)
                    return sigmoid(logits)

                def record_epoch(epoch):
                    require_finite_parameters()
                    logits = model.forward(x_train)
                    _require_finite(logits)
                    training_loss = loss.forward(logits, y_train)
                    record(epoch, training_loss, test_probabilities)

                record_epoch(0)
                for epoch in range(1, epoch_count + 1):
                    attempted_epoch = epoch
                    indices = batch_rng.permutation(sample_count) if shuffle else None
                    for start in range(0, sample_count, batch_size):
                        selection = (indices[start:start + batch_size] if shuffle
                                     else slice(start, start + batch_size))
                        batch_x, batch_y = x_train[:, selection], y_train[:, selection]
                        logits = model.forward(batch_x)
                        _require_finite(logits)
                        _require_finite(loss.forward(logits, batch_y))
                        model.backward(loss.backward())
                        model.step(settings.learning_rate, optimizer=optimizer)
                        require_finite_parameters()
                        updates_completed += 1
                    # Measure all samples at the final weights of this epoch,
                    # never average losses collected before different updates.
                    record_epoch(epoch)
            else:
                rng = np.random.default_rng(seed)
                initial_weights = rng.normal(0, INITIALIZATION_STD, feature_count)

                def record_epoch(epoch, weights, bias, training_loss):
                    nonlocal attempted_epoch, updates_completed
                    attempted_epoch = epoch
                    _require_finite(weights, bias)
                    # Check logits before sigmoid can conceal infinite values.
                    _require_finite(weights @ x_train + bias)

                    def test_probabilities():
                        _require_finite(weights @ x_test + bias)
                        return predict(weights, x_test, bias).reshape(1, -1)

                    updates_completed = epoch
                    record(epoch, training_loss, test_probabilities)
                    attempted_epoch = epoch + 1

                run_reg_log(
                    pd.DataFrame(x_train.T), pd.DataFrame(y_train.ravel()),
                    epoch_count, LEARNING_RATE, initial_weights, 0.0,
                    epoch_callback=record_epoch,
                )
    except FloatingPointError as exc:
        status, error = "failed", str(exc)

    evaluation_columns = ["evaluation_loss", "accuracy", "precision", "recall", "f1"]
    metric_columns = ["epoch", "training_loss", *evaluation_columns, "updates_completed"]
    history = pd.DataFrame(metric_rows, columns=metric_columns)
    losses = pd.DataFrame(loss_rows, columns=["epoch", "training_loss", "updates_completed"])
    final_metrics = {key: np.nan for key in evaluation_columns}
    if status == "completed":
        final_metrics.update({key: metric_rows[-1][key] for key in final_metrics})
    summary = {
        "run_name": config.label, "model_type": config.model_type,
        "hidden_widths": json.dumps(config.hidden_widths),
        "hidden_layers": len(config.hidden_widths), "normalized": config.normalized,
        "feature_count": feature_count, "parameter_count": parameter_count,
        "train_samples": x_train.shape[1], "test_samples": x_test.shape[1],
        "seed": seed, "split_seed": 42,
        "initialization": config.initialization.method,
        "initialization_std": (config.initialization.std
                               if config.initialization.method == "normal" else None),
        "output_initialization_std": (config.initialization.output_std
                                      if config.initialization.output_std is not None
                                      else config.initialization.std),
        "layer_initialization_stds": json.dumps(initialization_stds(
            feature_count, config.hidden_widths, config.initialization)),
        "initial_bias": 0.0, "learning_rate": config.optimizer.learning_rate,
        "optimizer": config.optimizer.method,
        "beta1": config.optimizer.beta1 if config.optimizer.method == "adam" else None,
        "beta2": config.optimizer.beta2 if config.optimizer.method == "adam" else None,
        "epsilon": config.optimizer.epsilon if config.optimizer.method == "adam" else None,
        "requested_batch_size": config.batch_size, "batch_size": batch_size,
        "shuffle": shuffle, "updates_per_epoch": (sample_count + batch_size - 1) // batch_size,
        "updates_completed": updates_completed, "metric_interval": metric_interval,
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
