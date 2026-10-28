"""Run five controlled Heart Disease experiment groups for lista3."""

import argparse
from pathlib import Path

from .experiments.run import run_test, run_tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metric-interval", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 0 or args.seed < 0 or args.metric_interval < 1:
        parser.error("epochs and seed must be nonnegative; metric-interval must be positive")
    run_tests(epoch_count=args.epochs, output_dir=args.output_dir, seed=args.seed,
              metric_interval=args.metric_interval)


if __name__ == "__main__":
    main()
