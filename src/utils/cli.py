"""Utility commands independent of the exercise lists."""

import fire

from .clear_plots import main as clear_plots


def main() -> None:
    fire.Fire({"clear_plots": clear_plots})


if __name__ == "__main__":
    main()
