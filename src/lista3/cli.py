"""Commands for lista3."""

import fire


def tests(epochs: int = 10000, output_dir: str | None = None, seed: int = 0,
          metric_interval: int = 10, test_case: str = "test_case1") -> None:
    """Run experiments for test_case1 or test_case2."""
    from .run_test import main
    main(epochs=epochs, output_dir=output_dir, seed=seed,
         metric_interval=metric_interval, test_case=test_case)


def main() -> None:
    fire.Fire({"tests": tests})


if __name__ == "__main__":
    main()
