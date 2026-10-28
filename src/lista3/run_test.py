"""Run the single normalized Heart Disease experiment for lista3."""

import argparse
from pathlib import Path

from .experiments.run import run_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run_test(epoch_count=args.epochs, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
