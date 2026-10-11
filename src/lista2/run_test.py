"""Compare named experiment groups: ``python -m lista2.run_test``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from time import perf_counter
from typing import Sequence, TypedDict
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from lista1 import get_pipeline, split_data
from lista1.utils import PlotManager
from .reg_log import cost, predict, run_reg_log
from .utils import DataFrameManager


@dataclass(frozen=True)
class Initialization:
    initial_w: float | Sequence[float] | np.ndarray = 0.0
    initial_b: float = 0.0
    initialization_distribution: str | None = None
    initialization_scale: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class StoppingSettings:
    epoch_count: int = 2000
    stop_condition: str = "epochs"
    tolerance: float = 1e-6


@dataclass(frozen=True)
class ExperimentConfig:
    alfa: float = 1.0
    initialization: Initialization = field(default_factory=Initialization)
    stopping: StoppingSettings = field(default_factory=StoppingSettings)


class RunOverrides(TypedDict, total=False):
    alfa: float
    initial_w: float | Sequence[float] | np.ndarray
    initial_b: float
    epoch_count: int
    stop_condition: str
    tolerance: float
    initialization_distribution: str | None
    initialization_scale: float
    seed: int


def _resolve_config(baseline: ExperimentConfig, overrides: RunOverrides) -> ExperimentConfig:
    if not isinstance(overrides, dict):
        raise ValueError("Each run must contain a dictionary of parameter overrides")
    unknown = overrides.keys() - RunOverrides.__annotations__.keys()
    if unknown:
        raise ValueError(f"Unknown parameter overrides: {', '.join(map(str, unknown))}")
    explicit = overrides.keys() & {"initial_w", "initial_b"}
    distribution = overrides.get("initialization_distribution")
    if distribution is not None and explicit:
        raise ValueError("Distribution settings cannot be combined with explicit initial weights/bias")
    initial = baseline.initialization
    if distribution is not None:
        initial = replace(initial, initial_w=0.0, initial_b=0.0)
    elif explicit:
        initial = replace(initial, initialization_distribution=None)
    initial = replace(initial, **{
        key: overrides[key] for key in (
            "initial_w", "initial_b", "initialization_distribution", "initialization_scale", "seed"
        ) if key in overrides
    })
    if initial.initialization_distribution is None and overrides.keys() & {"initialization_scale", "seed"}:
        raise ValueError("Scale and seed overrides require a random initialization distribution")
    return replace(
        baseline,
        alfa=overrides.get("alfa", baseline.alfa),
        initialization=initial,
        stopping=replace(
            baseline.stopping,
            **{key: overrides[key] for key in ("epoch_count", "stop_condition", "tolerance") if key in overrides},
        ),
    )


def _validate_config(config: ExperimentConfig) -> None:
    if not np.isfinite(config.alfa) or config.alfa <= 0:
        raise ValueError("alfa must be finite and positive")
    initial = config.initialization
    if initial.initialization_distribution not in {None, "normal", "uniform"}:
        raise ValueError("initialization_distribution must be 'normal', 'uniform', or None")
    if not np.isfinite(initial.initialization_scale) or initial.initialization_scale <= 0:
        raise ValueError("initialization_scale must be finite and positive")
    if isinstance(initial.seed, bool) or not isinstance(initial.seed, (int, np.integer)) or initial.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    weights = np.asarray(initial.initial_w, dtype=float)
    if weights.ndim > 1 or not np.isfinite(weights).all():
        raise ValueError("initial_w must be a finite scalar or one-dimensional vector")
    if not np.isfinite(initial.initial_b):
        raise ValueError("initial_b must be finite")
    stopping = config.stopping
    if (
        isinstance(stopping.epoch_count, bool)
        or not isinstance(stopping.epoch_count, (int, np.integer))
        or stopping.epoch_count < 0
    ):
        raise ValueError("epoch_count must be a nonnegative integer")
    if stopping.stop_condition not in {"epochs", "convergence"}:
        raise ValueError("stop_condition must be 'epochs' or 'convergence'")
    if not np.isfinite(stopping.tolerance) or stopping.tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")


def _initial_parameters(initial: Initialization, feature_count: int) -> tuple[np.ndarray, float]:
    if initial.initialization_distribution is not None:
        generator = np.random.default_rng(initial.seed)
        if initial.initialization_distribution == "normal":
            parameters = generator.normal(0, initial.initialization_scale, feature_count + 1)
        else:
            bound = np.sqrt(3) * initial.initialization_scale
            parameters = generator.uniform(-bound, bound, feature_count + 1)
        return parameters[:-1], float(parameters[-1])
    weights = np.asarray(initial.initial_w, dtype=float)
    if weights.ndim == 0:
        weights = np.full(feature_count, weights.item())
    if weights.shape != (feature_count,):
        raise ValueError(f"initial_w must have {feature_count} weights")
    return weights.copy(), float(initial.initial_b)


def _evaluate(weights: np.ndarray, bias: float, features: np.ndarray, targets: np.ndarray) -> dict:
    probabilities = predict(weights, features.T, bias)
    predictions = probabilities >= 0.5
    tp = np.count_nonzero(predictions & (targets == 1))
    fp = np.count_nonzero(predictions & (targets == 0))
    fn = np.count_nonzero(~predictions & (targets == 1))
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "accuracy": float(np.mean(predictions == targets)),
        "evaluation_loss": float(np.mean(cost(probabilities, targets))),
    }


def _prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    x_train, x_test, y_train, y_test = split_data()
    preprocessor = get_pipeline()
    train_values = preprocessor.fit_transform(x_train)
    test_values = preprocessor.transform(x_test)
    names = preprocessor.get_feature_names_out()

    def as_frame(values, index):
        if hasattr(values, "toarray"):
            values = values.toarray()
        return pd.DataFrame(values, columns=names, index=index)

    mapping = {"Healthy": 0, "Disease": 1}
    return (
        as_frame(train_values, x_train.index),
        as_frame(test_values, x_test.index),
        y_train.map(mapping).to_frame(),
        y_test.map(mapping).to_numpy(dtype=int),
    )


def _save_group_plots(
    summary: pd.DataFrame, history: pd.DataFrame, manager: PlotManager, folder: str,
) -> None:
    sns.set_theme(style="whitegrid")
    group = summary.iloc[0]["group"]
    run_ids = summary["run_id"].tolist()
    if len(run_ids) == 1:
        group = f"{group}: {summary.iloc[0]['run_name']}"
    labels = dict(zip(summary["run_id"], summary["label"]))
    palette = dict(zip(run_ids, sns.color_palette("husl", len(run_ids))))
    baseline_ids = summary.loc[summary["is_baseline"], "run_id"].tolist()
    for run_id in baseline_ids:
        palette[run_id] = "black"

    def draw_curves(ax, value):
        for run_id in run_ids:
            selected = history.loc[history["run_id"] == run_id]
            sns.lineplot(
                data=selected, x="epoch", y=value, color=palette[run_id],
                label=fill(labels[run_id], 38), estimator=None,
                linestyle="--" if run_id in baseline_ids else "-",
                linewidth=1.8 if run_id in baseline_ids else 1.0,
                marker="o" if len(selected) == 1 else None, ax=ax,
            )
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, max(1, float(history["epoch"].max())) * 1.02)
        minimum = float(history[value].min())
        maximum = float(history[value].max())
        padding = max((maximum - minimum) * 0.05, 0.01)
        lower, upper = max(0, minimum - padding), maximum + padding
        if value != "training_loss":
            upper = min(1, upper)
        ax.set_ylim(lower, upper)

    fig, ax = plt.subplots(figsize=(10, 6))
    draw_curves(ax, "training_loss")
    ax.legend(fontsize=9)
    ax.set(title=f"{group}: training cost", xlabel="Epoch", ylabel="Training loss")
    fig.tight_layout()
    manager.save_plot(fig, f"{folder}/cost")

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, metric in zip(axes, ("f1", "precision", "recall")):
        draw_curves(ax, metric)
        ax.set(title=metric.upper() if metric == "f1" else metric.capitalize())
        ax.get_legend().remove()
    axes[0].set_ylabel("Evaluation score")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(f"{group}: evaluation learning curves")
    fig.tight_layout(rect=(0, 0.16, 1, 0.95))
    manager.save_plot(fig, f"{folder}/metrics")


def _initialization_summary(summary: pd.DataFrame) -> pd.DataFrame:
    random_runs = summary.loc[~summary["is_baseline"] & summary["initialization_distribution"].notna()]
    rows = []
    for group, runs in random_runs.groupby("group", sort=False):
        # Seed statistics describe repeated draws of one initialization case.
        if len(runs[["initialization_distribution", "initialization_scale"]].drop_duplicates()) != 1:
            continue
        row = {"group": group, "seed_count": len(runs),
               "target_cost": runs.iloc[0]["target_cost"],
               "seeds_reached_target": int(runs["first_epoch_at_target"].notna().sum())}
        for column in ("f1", "precision", "recall", "completed_epochs", "training_seconds", "first_epoch_at_target"):
            row[f"{column}_mean"] = runs[column].mean()
            row[f"{column}_std"] = runs[column].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def run_tests(
    test_groups: dict[str, dict[str, RunOverrides]],
    *,
    baseline: ExperimentConfig | None = None,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Compare runs, returning summaries, epoch-level metrics, and output path.

    Wall-clock training_seconds includes evaluation diagnostics at every epoch.
    Random initialization uses a local seeded generator for weights and bias.
    """
    if not isinstance(test_groups, dict) or not test_groups:
        raise ValueError("test_groups must be a nonempty dictionary")
    baseline = baseline if baseline is not None else ExperimentConfig()
    experiments = [(None, "Baseline", baseline)]
    for group, runs in test_groups.items():
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Group names must be nonempty strings")
        if not isinstance(runs, dict) or not runs:
            raise ValueError(f"Group {group!r} must contain a nonempty run dictionary")
        for name, overrides in runs.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Run names must be nonempty strings")
            experiments.append((group, name, _resolve_config(baseline, overrides)))
    for group, name, config in experiments:
        try:
            _validate_config(config)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid configuration for {group!r}/{name!r}: {error}") from error

    x_train, x_test, y_train, y_test = _prepare_data()
    prepared = []
    for group, name, config in experiments:
        initial_w, initial_b = _initial_parameters(config.initialization, x_train.shape[1])
        prepared.append((group, name, config, initial_w, initial_b))

    summary_rows, history_rows = [], []
    test_features = x_test.to_numpy(dtype=float)
    reference_config = prepared[0][2]
    reference_w, reference_b = prepared[0][3:]
    reference_result = None
    for number, (group, name, config, initial_w, initial_b) in enumerate(prepared):
        run_id = f"run_{number:03d}"
        stopping = config.stopping
        reuse = (
            group is not None and config.alfa == reference_config.alfa
            and config.stopping == reference_config.stopping
            and np.array_equal(initial_w, reference_w) and initial_b == reference_b
        )
        if reuse:
            weights, bias, losses, observations, elapsed = reference_result
        else:
            observations = []

            def record_epoch(epoch, weights, bias, loss):
                observations.append({
                    "epoch": epoch, "training_loss": loss,
                    **_evaluate(weights, bias, test_features, y_test),
                })

            started = perf_counter()
            weights, bias, losses = run_reg_log(
                x_train, y_train, stopping.epoch_count, config.alfa,
                initial_w, initial_b, stopping.stop_condition, stopping.tolerance,
                epoch_callback=record_epoch,
            )
            elapsed = perf_counter() - started
            if group is None:
                reference_result = weights, bias, losses, observations, elapsed
        initial = config.initialization
        stop_reason = "epoch_limit"
        if stopping.stop_condition == "convergence" and len(losses) > 1 and abs(losses[-1] - losses[-2]) <= stopping.tolerance:
            stop_reason = "tolerance_reached"
        row = {
            "run_id": run_id, "run_name": name, "is_baseline": group is None,
            "label": "Baseline (shared)" if group is None else f"{name} ({run_id})",
            "alfa": config.alfa, "initial_w": initial_w.tolist(),
            "initial_b": initial_b,
            "initialization_distribution": initial.initialization_distribution,
            "initialization_scale": initial.initialization_scale,
            "seed": initial.seed if initial.initialization_distribution is not None else None,
            "reused_baseline": reuse,
            "final_w": weights.tolist(), "final_b": float(bias),
            "requested_epochs": stopping.epoch_count, "completed_epochs": len(losses) - 1,
            "stop_condition": stopping.stop_condition, "tolerance": stopping.tolerance,
            "stop_reason": stop_reason,
            "initial_training_loss": losses[0], "final_training_loss": losses[-1],
            "training_seconds": elapsed,
            **{key: observations[-1][key] for key in ("accuracy", "f1", "precision", "recall", "evaluation_loss")},
        }
        # Reuse the one fitted baseline in each group's result tables.
        for destination in test_groups if group is None else (group,):
            summary_rows.append({**row, "group": destination})
            history_rows.extend(
                {"run_id": run_id, "run_name": name, "is_baseline": group is None,
                 "group": destination, **observation}
                for observation in observations
            )

    summary = pd.DataFrame(summary_rows)
    summary["initialization_distribution"] = summary["initialization_distribution"].astype("string")
    summary["seed"] = pd.array(summary["seed"], dtype="Int64")
    history = pd.DataFrame(history_rows)
    target_cost = reference_result[2][-1] + 0.01
    summary["target_cost"] = target_cost
    reached = history.loc[history["training_loss"] <= target_cost].groupby("run_id")["epoch"].min()
    summary["first_epoch_at_target"] = pd.array(summary["run_id"].map(reached), dtype="Int64")
    manager = PlotManager(
        output_dir if output_dir is not None else Path(__file__).parent / "plots"
    )
    data_manager = DataFrameManager(run_dir=manager.run_dir)
    # Both returned tables follow group order, with the baseline first.
    summary = pd.concat([summary.loc[summary["group"] == group] for group in test_groups], ignore_index=True)
    history = pd.concat([history.loc[history["group"] == group] for group in test_groups], ignore_index=True)
    for number, group in enumerate(test_groups, start=1):
        folder = f"group_{number:03d}"
        group_summary = summary.loc[summary["group"] == group]
        group_history = history.loc[history["group"] == group]
        saved_summary = group_summary.copy()
        for column in ("initial_w", "final_w"):
            saved_summary[column] = saved_summary[column].map(json.dumps)
        data_manager.save_dataframe(saved_summary, f"{folder}/summary")
        data_manager.save_dataframe(group_history, f"{folder}/loss_history")
        _save_group_plots(group_summary, group_history, manager, folder)
        # Draw each result from the existing history, without additional fits.
        for run_id in group_summary["run_id"]:
            _save_group_plots(
                group_summary.loc[group_summary["run_id"] == run_id],
                group_history.loc[group_history["run_id"] == run_id],
                manager, f"{folder}/runs/{run_id}",
            )
    aggregated = _initialization_summary(summary)
    if not aggregated.empty:
        data_manager.save_dataframe(aggregated, "initialization_summary")
        print("Initialization results (mean and sample standard deviation):")
        compact = aggregated[["group", "seed_count", "seeds_reached_target"]].copy()
        for metric in ("f1", "precision", "recall", "completed_epochs", "training_seconds"):
            compact[metric] = [
                f"{mean:.4f} ± {std:.4f}" for mean, std in
                zip(aggregated[f"{metric}_mean"], aggregated[f"{metric}_std"])
            ]
        print(compact.to_string(index=False))
    return summary, history, manager.run_dir


def build_test_groups() -> dict[str, dict[str, RunOverrides]]:
    """The agreed classroom scenarios; random cases each repeat seeds 0–4."""
    groups = {"Learning rate": {
        f"alfa={alfa:g}": {"alfa": alfa} for alfa in (0.001, 0.01, 0.1, 1.0, 10.0)
    }}
    initialization_cases = (
        ("Narrow normal (std=0.01)", "normal", 0.01),
        ("Standard normal (std=1)", "normal", 1.0),
        ("Matched uniform (std=1)", "uniform", 1.0),
        ("Wide normal (std=10)", "normal", 10.0),
    )
    for name, distribution, scale in initialization_cases:
        groups[name] = {
            f"Seed {seed}": {"initialization_distribution": distribution,
                             "initialization_scale": scale, "seed": seed}
            for seed in range(5)
        }
    groups["Epoch budget"] = {
        f"{epochs} epochs": {"epoch_count": epochs} for epochs in (100, 500, 2000, 5000)
    }
    groups["Stopping condition"] = {
        "Fixed 5000 epochs": {"epoch_count": 5000},
        **{f"Tolerance {tolerance:g}": {
            "stop_condition": "convergence", "tolerance": tolerance, "epoch_count": 5000,
        } for tolerance in (1e-3, 1e-5, 1e-7)},
    }
    groups["Initialization comparison (seed=0)"] = {
        name: {"initialization_distribution": distribution,
               "initialization_scale": scale, "seed": 0}
        for name, distribution, scale in initialization_cases
    }
    return groups


def main() -> None:
    summary, _, run_dir = run_tests(
        build_test_groups(),
        baseline=ExperimentConfig(),
    )
    print(summary[["group", "run_name", "is_baseline", "completed_epochs", "accuracy", "f1", "precision", "recall"]].to_string(index=False))
    print(f"Saved experiment data and comparison plot to: {run_dir}")


if __name__ == "__main__":
    main()
