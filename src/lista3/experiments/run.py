"""Execute controlled experiment groups and save reusable reports."""

from datetime import datetime
from pathlib import Path
import re
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lista2.utils import DataFrameManager

from .config import ExperimentConfig
from .data import prepare_data, prepare_data_variants
from .plots import save_group_plots, save_run_dashboard, save_training_history
from .training import train_experiment
from .test_cases import TEST_CASES
from .test_cases.test_case2 import display_label


def _validate_settings(epoch_count, seed, metric_interval):
    for name, value, minimum in (
        ("epoch_count", epoch_count, 0), ("seed", seed, 0),
        ("metric_interval", metric_interval, 1),
    ):
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")


def _create_manager(output_dir, *, test_case="test_case1"):
    base = (Path(output_dir) if output_dir is not None
            else Path(__file__).resolve().parents[1] / "results")
    if output_dir is None and test_case == "test_case2":
        base = base / test_case
    base.mkdir(parents=True, exist_ok=True)
    run_dir = mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=base)
    return DataFrameManager(run_dir=run_dir)


def run_tests(test_groups=None, *, epoch_count=10000, seed=0, metric_interval=10,
              output_dir=None, test_case="test_case1"):
    """Train each distinct configuration once; return summary, metrics, directory."""
    _validate_settings(epoch_count, seed, metric_interval)
    if test_case not in TEST_CASES:
        raise ValueError(f"Unknown test case: {test_case!r}; choose from {tuple(TEST_CASES)}")
    if test_groups is not None and test_case != "test_case1":
        raise ValueError("Explicit test_groups cannot be combined with a nondefault test_case")
    variants = prepare_data_variants()
    d = variants[True][0].shape[0]
    if variants[False][0].shape[0] != d:
        raise ValueError("Preprocessing variants must have the same feature count")
    if test_groups is None:
        test_groups = TEST_CASES[test_case](d)
    if not isinstance(test_groups, dict) or not test_groups:
        raise ValueError("test_groups must be a nonempty dictionary")
    for name, configs in test_groups.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Group names must contain only letters, digits, '_' or '-'")
        if (not isinstance(configs, (list, tuple)) or not configs
                or any(not isinstance(config, ExperimentConfig) for config in configs)):
            raise ValueError("Each group must contain ExperimentConfig instances")

    configs = list(dict.fromkeys(config for group in test_groups.values() for config in group))
    run_ids = {config: f"run_{index:03d}" for index, config in enumerate(configs)}
    manager = _create_manager(output_dir, test_case=test_case)
    summaries, histories, losses = [], [], []
    for config in configs:
        run_id = run_ids[config]
        print(f"[{run_id}] {config.label}", flush=True)
        row, history, loss_history = train_experiment(
            config, variants[config.normalized], epoch_count=epoch_count,
            seed=seed, metric_interval=metric_interval,
        )
        if test_case == "test_case2":
            row.update(test_case=test_case, configured_hidden_layer_count=len(config.hidden_widths),
                       plot_label=display_label(config))
        summaries.append({"run_id": run_id, **row})
        histories.append(history.assign(run_id=run_id))
        losses.append(loss_history.assign(run_id=run_id))
        # Save each completed/failed run immediately, before rendering plots.
        manager.save_dataframe(pd.DataFrame([summaries[-1]]), f"runs/{run_id}/summary")
        manager.save_dataframe(histories[-1], f"runs/{run_id}/history")
        manager.save_dataframe(losses[-1], f"runs/{run_id}/loss_history")
        if row["status"] == "failed":
            print(f"  Failed at epoch {row['failed_epoch']}: {row['error']}", flush=True)

    summary = pd.DataFrame(summaries)
    history = pd.concat(histories, ignore_index=True)
    loss_history = pd.concat(losses, ignore_index=True)
    manager.save_dataframe(summary, "summary")
    manager.save_dataframe(history, "history")
    manager.save_dataframe(loss_history, "loss_history")
    palette = plt.get_cmap("tab10")
    colors = {run_id: palette(index % 10) for index, run_id in enumerate(run_ids.values())}
    memberships = []
    for name, group in test_groups.items():
        ids = list(dict.fromkeys(run_ids[config] for config in group))
        # Select in the group's declared order, keeping colors tied to run_id.
        selected_summary = summary.set_index("run_id").loc[ids].reset_index()
        selected_history = history.loc[history["run_id"].isin(ids)]
        selected_losses = loss_history.loc[loss_history["run_id"].isin(ids)]
        manager.save_dataframe(selected_summary, f"groups/{name}/summary")
        manager.save_dataframe(selected_history, f"groups/{name}/history")
        memberships.extend({"group": name, "run_id": run_id} for run_id in ids)
        save_group_plots(name, selected_summary, selected_history, selected_losses,
                         manager, colors, include_updates=test_case == "test_case2")
    manager.save_dataframe(pd.DataFrame(memberships), "groups")
    for run_id in run_ids.values():
        save_run_dashboard(
            summary.loc[summary["run_id"] == run_id],
            history.loc[history["run_id"] == run_id],
            loss_history.loc[loss_history["run_id"] == run_id], manager, colors,
        )
    print(summary[["run_id", "run_name", "status", "completed_epochs", "f1",
                   "recall", "precision"]].to_string(index=False))
    print(f"Saved experiment reports to: {manager.run_dir}")
    return summary, history, manager.run_dir


def run_test(*, epoch_count=2000, output_dir=None):
    """Preserve the single normalized d -> d -> 1 experiment interface."""
    _validate_settings(epoch_count, 0, 1)
    data = prepare_data()
    config = ExperimentConfig(hidden_widths=(data[0].shape[0],))
    row, _, history = train_experiment(config, data, epoch_count=epoch_count,
                                      seed=0, metric_interval=1)
    summary = pd.DataFrame([row])
    manager = _create_manager(output_dir)
    manager.save_dataframe(summary, "summary")
    manager.save_dataframe(history, "history")
    save_training_history(history, manager)
    print(summary[["completed_epochs", "status", "f1", "recall", "precision"]].to_string(index=False))
    print(f"Saved experiment data to: {manager.run_dir}")
    return summary, history, manager.run_dir
