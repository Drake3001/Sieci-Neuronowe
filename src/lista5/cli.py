"""Commands for lista5."""

import fire


def architecture(epochs=20, batch_size=128, learning_rate=0.001, seeds=(0,),
                 split_seed=0, device='auto', data_dir=None, output_dir=None,
                 baseline_dir=None, *, group=None):
    """Train one group: --group=baseline, channels, depth or kernels."""
    from .architecture.config import TrainingConfig, select_group

    try:
        variants, selected_group = select_group(group)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    from .architecture.run import run_architecture

    if isinstance(seeds, int):
        seeds = (seeds,)
    config = TrainingConfig(epochs, batch_size, learning_rate, tuple(seeds), split_seed, device)
    output = run_architecture(variants, (selected_group,), config, data_dir=data_dir,
                              output_dir=output_dir, baseline_dir=baseline_dir)
    print(f'Wyniki: {output}')


def architecture_report(run_dir):
    """Rebuild the plots in an existing architecture run directory."""
    from .architecture.report import generate_report

    generate_report(run_dir)
    print(f'Wykresy: {run_dir}')


def architecture_test(checkpoint, device='auto', data_dir=None, output_dir=None):
    """Evaluate the selected CNN checkpoint on the official test set."""
    from .architecture.config import VARIANTS
    from .architecture.test_checkpoint import evaluate_checkpoint

    output = evaluate_checkpoint(checkpoint, VARIANTS, device=device, data_dir=data_dir,
                                 output_dir=output_dir)
    print(f'Wyniki testu: {output}')


def main():
    fire.Fire({'architecture': architecture, 'architecture_report': architecture_report,
               'architecture_test': architecture_test})


if __name__ == '__main__':
    main()
