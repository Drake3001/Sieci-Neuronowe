"""Run the single normalized Heart Disease experiment for lista3."""

import argparse
from pathlib import Path
from tempfile import mkdtemp
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lista1 import get_pipeline, split_data
from lista2.reg_log import sigmoid
from .activation import Identity, Relu
from .layer import Layer
from .loss import BCEWithLogits
from .mlp import MLP


def _prepare_data():
    x_train, x_test, y_train, y_test = split_data()
    preprocessor = get_pipeline()

    def as_columns(values):
        if hasattr(values, "toarray"):
            values = values.toarray()
        return np.asarray(values, dtype=float).T

    mapping = {"Healthy": 0, "Disease": 1}
    return (
        as_columns(preprocessor.fit_transform(x_train)),
        as_columns(preprocessor.transform(x_test)),
        y_train.map(mapping).to_numpy(dtype=float).reshape(1, -1),
        y_test.map(mapping).to_numpy(dtype=float).reshape(1, -1),
    )


def _build_model(feature_count):
    generator = np.random.default_rng(0)
    return MLP([
        Layer(feature_count, feature_count,
              generator.normal(0, 0.01, (feature_count, feature_count)),
              np.zeros((feature_count, 1)),
              [Relu() for _ in range(feature_count)]),
        Layer(1, feature_count, generator.normal(0, 0.01, (1, feature_count)),
              np.zeros((1, 1)), [Identity()]),
    ])


def run_test(*, epoch_count=2000, output_dir=None):
    if (isinstance(epoch_count, bool)
            or not isinstance(epoch_count, (int, np.integer)) or epoch_count < 0):
        raise ValueError("epoch_count must be a nonnegative integer")
    x_train, x_test, y_train, y_test = _prepare_data()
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
            else Path(__file__).resolve().parents[2] / "reports" / "lista3")
    base.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=base))
    summary.to_csv(run_dir / "summary.csv", index=False)
    history.to_csv(run_dir / "history.csv", index=False)
    print(summary[["completed_epochs", "initial_training_loss", "final_training_loss",
                   "evaluation_loss", "accuracy", "precision", "recall", "f1"]].to_string(index=False))
    print(f"Saved experiment data to: {run_dir}")
    return summary, history, run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run_test(epoch_count=args.epochs, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
