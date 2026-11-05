"""Commands for lista1."""

import fire


def plots() -> None:
    """Generate data exploration plots."""
    from .data_exploration import main
    main()


def classify() -> None:
    """Run classification from lista1."""
    from .classify import classify as run
    run()


def main() -> None:
    fire.Fire({"plots": plots, "classify": classify})


if __name__ == "__main__":
    main()
