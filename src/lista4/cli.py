"""Commands for lista4."""

import fire


def comparison() -> None:
    """Run the PyTorch comparison experiment groups."""
    from .comparison.comparison import main
    main()


def main() -> None:
    fire.Fire({"comparison": comparison})


if __name__ == "__main__":
    main()
