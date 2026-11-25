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


def compare_logits(data_path: str | None = None, output_dir: str | None = None) -> None:
    """Compare forward logits while aligning weights and precision."""
    from .comparison.compare_logits import main
    kwargs = {'output_dir': output_dir}
    if data_path is not None:
        kwargs['data_path'] = data_path
    main(**kwargs)


def compare_bce(data_path: str | None = None, output_dir: str | None = None) -> None:
    """Compare historical and stable BCE on identical logits."""
    from .comparison.compare_bce import main
    kwargs = {'output_dir': output_dir}
    if data_path is not None:
        kwargs['data_path'] = data_path
    main(**kwargs)


def compare_gradients(data_path: str | None = None, output_dir: str | None = None) -> None:
    """Compare weight/bias gradients and 100 synchronized GD updates."""
    from .comparison.compare_gradients import main
    kwargs = {'output_dir': output_dir}
    if data_path is not None:
        kwargs['data_path'] = data_path
    main(**kwargs)


def baseline(epochs: int = 20, batch_size: int = 128, learning_rate: float = .001,
             seed: int = 0, device: str = 'auto', data_dir: str | None = None,
             output_dir: str | None = None) -> None:
    """Train the CIFAR-10 MLP baseline and export the model, metrics and figures."""
    from .baseline.run_baseline import main
    main(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
         seed=seed, device=device, data_dir=data_dir, output_dir=output_dir)


def main() -> None:
    fire.Fire({"comparison": comparison, "report": report, "depth_seed_check": depth_seed_check,
               "compare_logits": compare_logits, "compare_bce": compare_bce,
               "compare_gradients": compare_gradients, "baseline": baseline})


if __name__ == "__main__":
    main()
