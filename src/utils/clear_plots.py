import shutil
from pathlib import Path


def main(plots_directory: str | None = None, *, plots_path: str | None = None,
         all: bool = False) -> None:
    """Clear plot subdirectories, keeping the latest unless --all is specified.

    Supply a directory positionally or through --plots-path.
    The default is src/lista1/plots.
    """
    if plots_directory is not None and plots_path is not None:
        raise ValueError("Provide either a positional plots directory or --plots-path, not both.")

    selected_path = plots_directory if plots_directory is not None else plots_path
    plots_path = (Path(selected_path) if selected_path is not None
                  else Path(__file__).resolve().parents[1] / "lista1" / "plots")

    if not plots_path.is_dir():
        print(f"Plots directory not found at: {plots_path}")
        return

    subdirs = sorted(
        (p for p in plots_path.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not subdirs:
        print(f"No subdirectories found in: {plots_path}")
        return

    if all:
        print(f"Flag --all specified. Clearing all {len(subdirs)} plot directories...")
        to_delete = subdirs
    else:
        latest = subdirs[0]
        to_delete = subdirs[1:]
        print(f"Keeping latest directory: {latest.name}")

        if not to_delete:
            print("Only 1 plot directory present. Nothing to delete.")
            return

    for directory in to_delete:
        print(f"Deleting: {directory.name}")
        shutil.rmtree(directory)

    print("Cleanup completed successfully.")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
