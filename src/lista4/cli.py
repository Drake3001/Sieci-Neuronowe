"""Commands for lista4."""

import fire


def comparison() -> None:
    """Run the PyTorch comparison experiment groups."""
    from .comparison.comparison import main
    main()


def report(torch_dir: str, numpy_dir: str = 'src/lista3/results',
           output_dir: str = 'src/lista4/results/comparison/report') -> None:
    """Export figures and tables comparing saved PyTorch and NumPy results."""
    from .comparison.report import main
    main(torch_dir=torch_dir, numpy_dir=numpy_dir, output_dir=output_dir)


def depth_seed_check() -> None:
    """Repeat the two-hidden-layer experiment with three PyTorch seeds."""
    from .comparison.depth_seed_check import main
    main()


def main() -> None:
    fire.Fire({"comparison": comparison, "report": report, "depth_seed_check": depth_seed_check})


if __name__ == "__main__":
    main()
