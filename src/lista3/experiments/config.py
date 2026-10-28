"""Controlled experiment groups; identical configurations share one run."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ExperimentConfig:
    model_type: Literal["mlp", "logistic"] = "mlp"
    hidden_widths: tuple[int, ...] = ()
    normalized: bool = True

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

    @property
    def label(self) -> str:
        model = ("Logistic regression" if self.model_type == "logistic"
                 else f"MLP {list(self.hidden_widths)}")
        return f"{model}, {'standardized' if self.normalized else 'raw'}"


def build_test_groups(feature_count: int) -> dict[str, tuple[ExperimentConfig, ...]]:
    """Five groups, six MLP configurations and two logistic references."""
    d = int(feature_count)
    if d < 1:
        raise ValueError("feature_count must be positive")
    baseline = ExperimentConfig(hidden_widths=(d,))
    raw = ExperimentConfig(hidden_widths=(d,), normalized=False)
    return {
        "width": (ExperimentConfig(hidden_widths=(max(1, d // 4),)), baseline,
                  ExperimentConfig(hidden_widths=(4 * d,))),
        "normalization": (baseline, raw),
        "depth": (baseline, ExperimentConfig(hidden_widths=(d, d)),
                  ExperimentConfig(hidden_widths=(d, d, d))),
        "models_normalized": (baseline, ExperimentConfig(model_type="logistic")),
        "models_raw": (raw, ExperimentConfig(model_type="logistic", normalized=False)),
    }
