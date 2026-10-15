"""Compare lista1 GaussianNB with the custom logistic regression on one split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report
from sklearn.naive_bayes import GaussianNB

from lista1 import get_pipeline, split_data
from lista1.utils import PlotManager
from .reg_log import predict, run_reg_log
from .utils import DataFrameManager


def compare_models(output_dir=None, *, alfa=1.0, epochs=2000):
    if not np.isfinite(alfa) or alfa <= 0 or epochs < 0:
        raise ValueError("Require a finite positive alfa and nonnegative epochs")
    x_train, x_test, y_train, y_test = split_data()
    preprocessor = get_pipeline()
    train = preprocessor.fit_transform(x_train)
    test = preprocessor.transform(x_test)
    train = train.toarray() if hasattr(train, "toarray") else train
    test = test.toarray() if hasattr(test, "toarray") else test

    gaussian = GaussianNB().fit(train, y_train)
    weights, bias, _ = run_reg_log(
        pd.DataFrame(train), y_train.map({"Healthy": 0, "Disease": 1}).to_frame(),
        epochs, alfa, np.zeros(train.shape[1]), 0.0,
    )
    predictions = {
        "GaussianNB": gaussian.predict(test),
        "Logistic regression": np.where(predict(weights, test.T, bias) >= 0.5, "Disease", "Healthy"),
    }
    summary_rows, report_rows = [], []
    for model, predicted in predictions.items():
        report = classification_report(
            y_test, predicted, labels=["Disease", "Healthy"],
            target_names=["Disease", "Healthy"], output_dict=True, zero_division=0,
        )
        print(f"\n{model}")
        print(classification_report(y_test, predicted, labels=["Disease", "Healthy"], digits=3, zero_division=0))
        summary_rows.append({
            "model": model, "accuracy": report["accuracy"],
            "disease_f1": report["Disease"]["f1-score"],
            "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "alfa": alfa if model == "Logistic regression" else np.nan,
            "epochs": epochs if model == "Logistic regression" else np.nan,
        })
        report_rows.extend(
            {"model": model, "class_or_average": name, **values}
            for name, values in report.items() if isinstance(values, dict)
        )

    summary = pd.DataFrame(summary_rows)
    reports = pd.DataFrame(report_rows)
    manager = PlotManager(output_dir if output_dir is not None else Path(__file__).parent / "plots" / "model_comparison")
    data_manager = DataFrameManager(run_dir=manager.run_dir)
    data_manager.save_dataframe(summary, "summary")
    data_manager.save_dataframe(reports, "classification_reports")
    data_manager.save_dataframe(pd.DataFrame({
        "sample_index": x_test.index, "actual": y_test.to_numpy(), **predictions,
    }), "predictions")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    for ax, metric in zip(axes, ("precision", "recall", "f1-score")):
        sns.barplot(
            data=reports, x="class_or_average", y=metric, hue="model",
            order=["Disease", "Healthy", "macro avg", "weighted avg"],
            errorbar=None, ax=ax,
        )
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set(title=metric, xlabel="Class / average", ylabel="Score", ylim=(0, 1.12))
        ax.tick_params(axis="x", rotation=15)
        ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle(f"GaussianNB vs logistic regression (alfa={alfa:g}, epochs={epochs})")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    manager.save_plot(fig, "metrics_comparison")
    print(f"Saved comparison to: {manager.run_dir}")
    return summary, reports, manager.run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfa", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.alfa) or args.alfa <= 0 or args.epochs < 0:
        parser.error("Require a finite positive alfa and nonnegative epochs")
    compare_models(args.output_dir, alfa=args.alfa, epochs=args.epochs)


if __name__ == "__main__":
    main()
