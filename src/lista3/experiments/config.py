"""Controlled experiment groups; identical configurations share one run."""

from dataclasses import dataclass, field
import math
from typing import Literal


@dataclass(frozen=True)
class InitializationConfig:
    method: Literal["normal", "he"] = "normal"
    std: float = 0.01
    output_std: float | None = None

    def __post_init__(self):
        if self.method not in {"normal", "he"}:
            raise ValueError("initialization method must be 'normal' or 'he'")
        if isinstance(self.std, bool) or not math.isfinite(self.std) or self.std <= 0:
            raise ValueError("initialization std must be finite and positive")
        if self.output_std is not None and (
            isinstance(self.output_std, bool) or not math.isfinite(self.output_std)
            or self.output_std <= 0
        ):
            raise ValueError("output_std must be None or finite and positive")


@dataclass(frozen=True)
class OptimizerConfig:
    method: Literal["gd", "adam"] = "gd"
    learning_rate: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8

    def __post_init__(self):
        if self.method not in {"gd", "adam"}:
            raise ValueError("optimizer method must be 'gd' or 'adam'")
        if (isinstance(self.learning_rate, bool) or not math.isfinite(self.learning_rate)
                or self.learning_rate <= 0):
            raise ValueError("learning_rate must be finite and positive")
        for name, value in (("beta1", self.beta1), ("beta2", self.beta2)):
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if (isinstance(self.epsilon, bool) or not math.isfinite(self.epsilon)
                or self.epsilon <= 0):
            raise ValueError("epsilon must be finite and positive")


@dataclass(frozen=True)
class ExperimentConfig:
    model_type: Literal["mlp", "logistic"] = "mlp"
    hidden_widths: tuple[int, ...] = ()
    normalized: bool = True
    initialization: InitializationConfig = field(default_factory=InitializationConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    batch_size: int | None = None
    shuffle: bool = True

    def __post_init__(self):
        if self.model_type not in {"mlp", "logistic"}:
            raise ValueError("model_type must be 'mlp' or 'logistic'")
        if not isinstance(self.normalized, bool):
            raise ValueError("normalized must be a boolean")
        if not isinstance(self.hidden_widths, tuple) or any(
            isinstance(width, bool) or not isinstance(width, int) or width < 1
            for width in self.hidden_widths
        ):
            raise ValueError("hidden_widths must be a tuple of positive integers")
        if self.model_type == "logistic" and self.hidden_widths:
            raise ValueError("Logistic regression has no hidden layers")
        if not isinstance(self.initialization, InitializationConfig):
            raise ValueError("initialization must be an InitializationConfig")
        if not isinstance(self.optimizer, OptimizerConfig):
            raise ValueError("optimizer must be an OptimizerConfig")
        if self.batch_size is not None and (
            isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise ValueError("batch_size must be None or a positive integer")
        if not isinstance(self.shuffle, bool):
            raise ValueError("shuffle must be a boolean")
        if self.model_type == "logistic" and (
            self.initialization != InitializationConfig()
            or self.optimizer != OptimizerConfig()
            or self.batch_size is not None or not self.shuffle
        ):
            raise ValueError("Custom initialization, optimizers and batching are supported only for MLP")

    @property
    def label(self) -> str:
        model = ("Logistic regression" if self.model_type == "logistic"
                 else f"MLP {list(self.hidden_widths)}")
        label = f"{model}, {'standardized' if self.normalized else 'raw'}"
        details = []
        if self.initialization != InitializationConfig():
            details.append(f"init={self.initialization.method}, std={self.initialization.std:g}")
            if self.initialization.output_std is not None:
                details.append(f"output_std={self.initialization.output_std:g}")
        if self.optimizer != OptimizerConfig():
            optimizer = self.optimizer
            details.append(f"{optimizer.method}, lr={optimizer.learning_rate:g}")
            if optimizer.method == "adam":
                details.append(f"betas=({optimizer.beta1:g}, {optimizer.beta2:g}), eps={optimizer.epsilon:g}")
        if self.batch_size is not None:
            details.append(f"batch={self.batch_size}")
            details.append(f"shuffle={self.shuffle}")
        return label + ("; " + "; ".join(details) if details else "")


def build_test_groups(feature_count: int) -> dict[str, tuple[ExperimentConfig, ...]]:
    """Currently enabled experiment groups; preserve their chosen settings."""
    d = int(feature_count)
    if d < 1:
        raise ValueError("feature_count must be positive")
    baseline = ExperimentConfig(hidden_widths=(d,))
    raw = ExperimentConfig(hidden_widths=(d,), normalized=False)
    return {
        "width": (ExperimentConfig(hidden_widths=(max(1, d // 4),)), baseline,
                  ExperimentConfig(hidden_widths=(4 * d,))),
        "normalization": (baseline, raw),
        "depth": (baseline, ExperimentConfig(hidden_widths=(d, d),),ExperimentConfig(hidden_widths=(d,)*3),
                  ExperimentConfig(hidden_widths=(d,)*4),
                  ExperimentConfig(hidden_widths=(d,)*5), ExperimentConfig(hidden_widths=(d,)*10)),
        "models_normalized": (baseline, ExperimentConfig(model_type="logistic")),
        "models_raw": (raw, ExperimentConfig(model_type="logistic", normalized=False)),
    }
