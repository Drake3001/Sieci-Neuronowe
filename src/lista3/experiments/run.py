"""Run the single normalized Heart Disease experiment for lista3."""

from pathlib import Path
from tempfile import mkdtemp
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lista2.reg_log import sigmoid
from lista2.utils import DataFrameManager
from lista3.nn import BCEWithLogits, Identity, Layer, MLP, Relu

from .data import prepare_data
from .plots import save_training_history


def _build_model(feature_count):
    generator = np.random.default_rng(0)
    return MLP([
        Layer(feature_count, feature_count,
              generator.normal(0, 0.01, (feature_count, feature_count)),
              np.zeros((feature_count, 1)),
              Relu()),
        Layer(1, feature_count, generator.normal(0, 0.01, (1, feature_count)),
              np.zeros((1, 1)), Identity()),
    ])


def run_test(*, epoch_count=2000, output_dir=None):
    if (isinstance(epoch_count, bool)
            or not isinstance(epoch_count, (int, np.integer)) or epoch_count < 0):
        raise ValueError("epoch_count must be a nonnegative integer")
    x_train, x_test, y_train, y_test = prepare_data()
    model = _build_model(x_train.shape[0])
    loss = BCEWithLogits()
    logits = model.forward(x_train)
    initial_loss = loss.forward(logits, y_train)
    rows = [{"epoch": 0, "training_loss": initial_loss}]
    for epoch in range(1, epoch_count + 1):
        model.backward(loss.backward())
        model.step(0.01)
        logits = model.forward(x_train)
        training_loss = loss.forward(logits, y_train)
        if not np.isfinite(training_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        rows.append({"epoch": epoch, "training_loss": training_loss})

    test_logits = model.forward(x_test)
    evaluation_loss = loss.forward(test_logits, y_test)
    predictions = (sigmoid(test_logits) >= 0.5).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test.ravel(), predictions, average="binary", zero_division=0,
    )
    summary = pd.DataFrame([{
        "run_name": "normalized_d_d_1", "feature_count": x_train.shape[0],
        "hidden_neurons": x_train.shape[0], "hidden_layers": 1,
        "train_samples": x_train.shape[1], "test_samples": x_test.shape[1],
        "normalized": True, "seed": 0, "split_seed": 42,
        "initialization_std": 0.01, "initial_bias": 0.0,
        "learning_rate": 0.01, "batch_size": x_train.shape[1],
        "completed_epochs": epoch_count, "initial_training_loss": initial_loss,
        "final_training_loss": rows[-1]["training_loss"],
        "evaluation_loss": evaluation_loss,
        "accuracy": accuracy_score(y_test.ravel(), predictions),
        "precision": precision, "recall": recall, "f1": f1,
    }])
    history = pd.DataFrame(rows)
    base = (Path(output_dir) if output_dir is not None
            else Path(__file__).resolve().parents[3] / "reports" / "lista3")
    base.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=base))
    manager = DataFrameManager(run_dir=run_dir)
    manager.save_dataframe(summary, "summary")
    manager.save_dataframe(history, "history")
    save_training_history(history, manager)
    print(summary[["completed_epochs", "initial_training_loss", "final_training_loss",
                   "evaluation_loss", "accuracy", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Saved experiment data to: {run_dir}")
    return summary, history, run_dir
