"""Run a selected Heart Disease experiment case for lista3."""

from pathlib import Path

from .experiments.run import run_test, run_tests
from .experiments.test_cases import TEST_CASES


def main(epochs: int = 10000, output_dir: str | None = None, seed: int = 0,
         metric_interval: int = 10, test_case: str = "test_case1") -> None:
    """Run tests; test_case must be test_case1 or test_case2."""
    if epochs < 0 or seed < 0 or metric_interval < 1:
        raise ValueError("epochs and seed must be nonnegative; metric-interval must be positive")
    if test_case not in TEST_CASES:
        raise ValueError(f"Unknown test_case: {test_case!r}; choose from {tuple(TEST_CASES)}")
    run_tests(epoch_count=epochs, output_dir=Path(output_dir) if output_dir is not None else None,
              seed=seed, metric_interval=metric_interval, test_case=test_case)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
