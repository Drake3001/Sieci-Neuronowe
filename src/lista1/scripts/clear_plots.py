import argparse
import shutil
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Clear plot directories.")
    parser.add_argument(
        "plots_directory", nargs="?", type=Path,
        help="Path to the plots directory (alternative to --plots-path).",
    )
    parser.add_argument(
        "-a",
        "--all",
        action="store_true",
        dest="all",
        help="Delete all plot subdirectories instead of keeping the latest.",
    )
    parser.add_argument(
        "--plots-path",
        type=Path,
        default=None,
        help="Path to the plots directory (defaults to ../plots relative to this script).",
    )
    args = parser.parse_args()
    if args.plots_directory is not None and args.plots_path is not None:
        parser.error("Provide either a positional plots directory or --plots-path, not both.")

    plots_path = args.plots_directory if args.plots_directory is not None else args.plots_path
    if plots_path is None:
        plots_path = Path(__file__).resolve().parent.parent / "plots"

    if not plots_path.is_dir():
        print(f"Plots directory not found at: {plots_path}")
        sys.exit(0)

    subdirs = sorted(
        (p for p in plots_path.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not subdirs:
        print(f"No subdirectories found in: {plots_path}")
        sys.exit(0)

    if args.all:
        print(f"Flag --all specified. Clearing all {len(subdirs)} plot directories...")
        to_delete = subdirs
    else:
        latest = subdirs[0]
        to_delete = subdirs[1:]
        print(f"Keeping latest directory: {latest.name}")

        if not to_delete:
            print("Only 1 plot directory present. Nothing to delete.")
            sys.exit(0)

    for directory in to_delete:
        print(f"Deleting: {directory.name}")
        shutil.rmtree(directory)

    print("Cleanup completed successfully.")


if __name__ == "__main__":
    main()
