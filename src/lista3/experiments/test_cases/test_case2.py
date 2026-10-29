"""Controlled comparisons relative to the original normal/full-batch GD setup."""

from dataclasses import replace

from ..config import ExperimentConfig, InitializationConfig, OptimizerConfig


def build_test_groups(feature_count: int, *, hidden_layer_count: int = 1
                      ) -> dict[str, tuple[ExperimentConfig, ...]]:
    if (isinstance(hidden_layer_count, bool) or not isinstance(hidden_layer_count, int)
            or hidden_layer_count < 1):
        raise ValueError("hidden_layer_count must be a positive integer")
    d = int(feature_count)
    if d < 1:
        raise ValueError("feature_count must be positive")
    baseline = ExperimentConfig(
        hidden_widths=(d,) * hidden_layer_count,
        initialization=InitializationConfig(std=0.01, output_std=0.01),
    )
    return {
        # "batching": (baseline, replace(baseline, batch_size=1),
        #              replace(baseline, batch_size=32)),
        "initialization": (
            baseline,
            replace(baseline, initialization=InitializationConfig(std=0.01, output_std=0.01)),
            replace(baseline, initialization=InitializationConfig(method="he", output_std=0.01)),
            replace(baseline, initialization=InitializationConfig(std=1, output_std=0.01)),
        ),
        # "optimizer": (baseline, replace(baseline, optimizer=OptimizerConfig(method="adam"))),
    }


def display_label(config: ExperimentConfig) -> str:
    initialization = ("He" if config.initialization.method == "he"
                      else f"Normal std={config.initialization.std:g}")
    optimizer = "Adam" if config.optimizer.method == "adam" else "GD"
    batch = "full batch" if config.batch_size is None else f"batch={config.batch_size}"
    return f"{initialization} | {optimizer} | {batch}"
