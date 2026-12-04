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


def architecture_report(run_dir, *, cnn_baseline_dir=None, output_dir=None):
    """Rebuild the plots in an existing architecture run directory."""
    from .architecture.report import generate_report

    try:
        generate_report(run_dir, cnn_baseline_dir=cnn_baseline_dir, output_dir=output_dir)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wykresy: {output_dir or run_dir}')


def architecture_test(checkpoint, device='auto', data_dir=None, output_dir=None):
    """Evaluate the selected CNN checkpoint on the official test set."""
    from .architecture.config import VARIANTS
    from .architecture.test_checkpoint import evaluate_checkpoint

    output = evaluate_checkpoint(checkpoint, VARIANTS, device=device, data_dir=data_dir,
                                 output_dir=output_dir)
    print(f'Wyniki testu: {output}')


def regularization(epochs=20, batch_size=128, learning_rate=0.001, seeds=(0,),
                   split_seed=0, device='auto', data_dir=None, output_dir=None, *,
                   group=None, model=None, variant=None):
    """Train a regularization group or select a single trial with --variant."""
    from .architecture.config import TrainingConfig
    from .regularization.run import run_regularization

    if isinstance(seeds, int):
        seeds = (seeds,)
    try:
        config = TrainingConfig(epochs, batch_size, learning_rate, tuple(seeds), split_seed, device)
        output = run_regularization(group, model, config, data_dir=data_dir,
                                    output_dir=output_dir, trial_id=variant)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {output}')


def regularization_extend(checkpoint, additional_epochs=20, output_dir=None):
    """Continue Dropout p=0.50 from the final saved weights with a fresh AdamW."""
    from .regularization.extend import extend_dropout

    try:
        output = extend_dropout(checkpoint, additional_epochs=additional_epochs,
                                output_dir=output_dir)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki dogrywki: {output}')


def regularization_report(*, baseline_dir=None, dropout_dir=None, weight_decay_dir=None,
                          batch_norm_dir=None, output_dir=None):
    """Compare saved regularization groups with a saved AdamW baseline."""
    from .regularization.report import generate_report

    if not baseline_dir:
        raise SystemExit('Wskaż katalog baseline AdamW przez --baseline-dir')
    try:
        output = generate_report(baseline_dir, dropout_dir=dropout_dir,
                                 weight_decay_dir=weight_decay_dir, batch_norm_dir=batch_norm_dir,
                                 output_dir=output_dir)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Raport: {output}')


def transfer_prepare(*, data_dir=None, weights_dir=None, cifar_archive=None, import_weights_dir=None):
    """Verify local CIFAR-10 and prepare the two ImageNet weight files."""
    from .transfer.assets import prepare_assets

    try:
        paths = prepare_assets(data_dir, weights_dir, cifar_archive, import_weights_dir)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    for model, path in paths.items():
        print(f'{model}: {path}')


def transfer_smoke(*, data_dir=None, weights_dir=None):
    """Check both transfer models at 32×32 and 224×224 on CPU, offline."""
    from .transfer.smoke import run_smoke

    try:
        run_smoke(data_dir=data_dir, weights_dir=weights_dir)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


def transfer_train(config, *, data_dir=None, weights_dir=None, device='auto', output_dir=None):
    """Train one transfer experiment from a JSON configuration, offline."""
    from .transfer.run import read_config, run_training

    try:
        output = run_training(read_config(config), data_dir=data_dir, weights_dir=weights_dir,
                              device=device, output_dir=output_dir)
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki: {output}')


def transfer_test(checkpoint, *, data_dir=None, device='auto', output_dir=None):
    """Evaluate a transfer checkpoint on the official CIFAR-10 test split, offline."""
    from .transfer.run import run_evaluation

    try:
        output = run_evaluation(checkpoint, data_dir=data_dir, device=device, output_dir=output_dir)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Wyniki testu: {output}')


def transfer_compare(manifest, *, variants=None, output_dir=None):
    """Compare saved transfer runs listed in a JSON manifest, offline."""
    from .transfer.compare import compare_runs

    try:
        output, winner = compare_runs(manifest, variants=variants, output_dir=output_dir)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Porównanie: {output}')
    print(f"Wybrany checkpoint ({winner['variant']}): {winner['checkpoint']}")


def transfer_gradcam(checkpoint, *, samples_file=None, data_dir=None, device='auto', output_dir=None):
    """Run a Layer GradCAM pilot on validation samples or on supplied test indices."""
    try:
        from .transfer.gradcam import run_gradcam
    except ModuleNotFoundError as exc:
        if exc.name != 'captum':
            raise
        raise SystemExit('Zainstaluj Captum przez uv sync --extra interpretability') from None

    try:
        output = run_gradcam(checkpoint, samples_file=samples_file, data_dir=data_dir,
                             device=device, output_dir=output_dir)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Layer GradCAM: {output}')


def transfer_attribution(checkpoint, *, samples_file, data_dir=None, device='auto', output_dir=None):
    """Compare Saliency, Layer GradCAM and Occlusion on the supplied CIFAR-10 indices."""
    try:
        from .transfer.attribution import run_attribution
    except ModuleNotFoundError as exc:
        if exc.name != 'captum':
            raise
        raise SystemExit('Zainstaluj Captum przez uv sync --extra interpretability') from None

    try:
        output = run_attribution(checkpoint, samples_file=samples_file, data_dir=data_dir,
                                 device=device, output_dir=output_dir)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    print(f'Mapy istotności: {output}')


def main():
    fire.Fire({'architecture': architecture, 'architecture_report': architecture_report,
               'architecture_test': architecture_test, 'regularization': regularization,
               'regularization_extend': regularization_extend,
               'regularization_report': regularization_report,
               'transfer_prepare': transfer_prepare, 'transfer_smoke': transfer_smoke,
               'transfer_train': transfer_train, 'transfer_test': transfer_test,
               'transfer_compare': transfer_compare, 'transfer_gradcam': transfer_gradcam,
               'transfer_attribution': transfer_attribution})


if __name__ == '__main__':
    main()
