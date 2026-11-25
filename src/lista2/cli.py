"""Commands for lista2."""

import fire


def tests() -> None:
    """Run the lista2 experiment groups."""
    from .run_test import main
    main()


def compare_gaussian_nb(alfa: float = 1.0, epochs: int = 2000,
                        output_dir: str | None = None) -> None:
    """Compare Gaussian NB with logistic regression."""
    from .compare_gaussian_nb import main
    main(alfa=alfa, epochs=epochs, output_dir=output_dir)


def summary_barplots(summary_path: str, output_dir: str | None = None,
                     exclude_baseline: bool = False, full_scale: bool = False) -> None:
    """Generate plots from summary.csv without training."""
    from .summary_barplots import main
    main(summary_path, output_dir=output_dir,
         exclude_baseline=exclude_baseline, full_scale=full_scale)


def main() -> None:
    fire.Fire({"tests": tests, "compare_gaussian_nb": compare_gaussian_nb,
               "summary_barplots": summary_barplots})


if __name__ == "__main__":
    main()
