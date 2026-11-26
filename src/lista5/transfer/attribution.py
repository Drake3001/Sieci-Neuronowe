"""Compare three Captum methods on the same CIFAR-10 images."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import LayerGradCam, Occlusion, Saliency

from lista5.architecture.run import new_output
from lista5.training import resolve_device
from .gradcam import gradcam_maps, load_attribution_samples, restore_resnet_for_attribution
from .models import IMAGENET_MEAN, IMAGENET_STD
from .run import save_json


WINDOW = 45
STEP = 22
BASELINE = 0.0
PERTURBATIONS_PER_EVAL = 16
SALIENCY_QUANTILE = 0.99


def control_windows(heatmap):
    """Pick full, disjoint windows from the Occlusion grid using the GradCAM map."""
    height, width = heatmap.shape
    scores = {
        (y, x): heatmap[y:y + WINDOW, x:x + WINDOW].mean().item()
        for y in range(0, height - WINDOW + 1, STEP)
        for x in range(0, width - WINDOW + 1, STEP)
    }
    high = max(scores, key=scores.__getitem__)
    disjoint = (point for point in scores
                if any(abs(first - second) >= WINDOW for first, second in zip(point, high)))
    low = min(disjoint, key=scores.__getitem__)
    return high, low


@torch.no_grad()
def measure_control(model, inputs, target, original, heatmap):
    high, low = control_windows(heatmap)
    masked = inputs.repeat(2, 1, 1, 1)
    for image, (y, x) in zip(masked, (high, low), strict=True):
        image[:, y:y + WINDOW, x:x + WINDOW] = BASELINE
    high_logit, low_logit = model(masked)[:, target].tolist()
    return {
        'original_logit': original,
        'window_size': WINDOW,
        'high_y': high[0], 'high_x': high[1], 'high_masked_logit': high_logit,
        'high_logit_drop': original - high_logit,
        'low_y': low[0], 'low_x': low[1], 'low_masked_logit': low_logit,
        'low_logit_drop': original - low_logit,
    }


def scale_for_display(values, maximum, *, signed=False):
    if maximum <= 0:
        return torch.zeros_like(values)
    return (values / maximum).clamp(-1 if signed else 0, 1)


def plot_attributions(output, cases, images, maps):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    pages = []
    for correct, title in ((False, 'Pomyłki'), (True, 'Trafienia')):
        indices = [index for index, case in enumerate(cases) if case['correct'] == correct]
        pages.extend((title, indices[start:start + 4]) for start in range(0, len(indices), 4))
    for page, (title, indices) in enumerate(pages, start=1):
        fig, axes = plt.subplots(len(indices), 4, squeeze=False, figsize=(10, 2.75 * len(indices)),
                                 layout='constrained')
        fig.suptitle(f'{title} modelu ResNet18\n'
                     'Occlusion · Czerwony oznacza spadek logitu, a niebieski jego wzrost', fontsize=13)
        try:
            for row, index in zip(axes, indices, strict=True):
                case = cases[index]
                rgb = (images[index] * std + mean).clamp(0, 1).permute(1, 2, 0)
                saliency = maps['saliency'][index].abs().mean(dim=0)
                gradcam = maps['gradcam_upsampled'][index]
                occlusion = maps['occlusion'][index].mean(dim=0)
                overlays = (
                    scale_for_display(saliency, torch.quantile(saliency, SALIENCY_QUANTILE)),
                    scale_for_display(gradcam, gradcam.max()),
                    scale_for_display(occlusion, occlusion.abs().max(), signed=True),
                )
                for ax in row:
                    ax.imshow(rgb)
                    ax.axis('off')
                row[0].set_title(f"#{case['index']} · {case['true_class']} → {case['predicted_class']}",
                                 fontsize=10)
                for ax, heatmap, title, signed in zip(
                        row[1:], overlays, ('Saliency', 'Layer GradCAM', 'Occlusion'),
                        (False, False, True), strict=True):
                    ax.imshow(heatmap, cmap='RdBu_r' if signed else 'inferno',
                              vmin=-1 if signed else 0, vmax=1, alpha=.72 * heatmap.abs().numpy())
                    ax.set_title(title, fontsize=11)
            fig.savefig(output / f'attribution_{page:02}.png', dpi=240, facecolor='white')
        finally:
            plt.close(fig)


def run_attribution(checkpoint_path, *, samples_file, data_dir=None, device='auto', output_dir=None):
    if samples_file is None:
        raise ValueError('Wskaż plik próbek przez --samples-file')
    device = resolve_device(device)
    path = Path(checkpoint_path).resolve()
    checkpoint, config, model = restore_resnet_for_attribution(path, device)
    split, dataset, indices = load_attribution_samples(path, checkpoint, config, samples_file, data_dir)
    classes = checkpoint['classes']
    saliency = Saliency(model)
    gradcam = LayerGradCam(model, model.extractor.layer4)
    occlusion = Occlusion(model)
    cases, images, controls = [], [], []
    maps = {'saliency': [], 'gradcam_raw': [], 'gradcam_upsampled': [], 'occlusion': []}
    for index in indices:
        image, actual = dataset[index]
        inputs = image.unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inputs)[0]
            target = logits.argmax().item()
            original = logits[target].item()

        # Keep signed gradients and Occlusion deltas in the archive.
        saliency_map = saliency.attribute(inputs.requires_grad_(), target=target,
                                          abs=False).detach().cpu()[0]
        raw, upsampled = gradcam_maps(gradcam, inputs, target)
        occlusion_map = occlusion.attribute(
            inputs.detach(), target=target, baselines=BASELINE, sliding_window_shapes=(3, WINDOW, WINDOW),
            strides=(3, STEP, STEP), perturbations_per_eval=PERTURBATIONS_PER_EVAL).detach().cpu()[0]
        for method, values in (('saliency', saliency_map), ('occlusion', occlusion_map)):
            if values.shape != image.shape or not torch.isfinite(values).all():
                raise RuntimeError(f'Nieprawidłowa mapa {method} dla obrazu {index}')
        control = measure_control(model, inputs.detach(), target, original, upsampled)
        if not np.isfinite(list(control.values())).all():
            raise RuntimeError(f'Nieprawidłowy logit w próbie zasłaniania obrazu {index}')

        cases.append({'index': index, 'true_class': classes[actual], 'predicted_class': classes[target],
                      'target_class_index': target, 'correct': actual == target})
        images.append(image)
        controls.append(dict(index=index, **control))
        maps['saliency'].append(saliency_map)
        maps['gradcam_raw'].append(raw)
        maps['gradcam_upsampled'].append(upsampled)
        maps['occlusion'].append(occlusion_map)

    output = new_output(output_dir or path.parent / 'attribution')
    plot_attributions(output, cases, images, maps)
    np.savez_compressed(output / 'attribution_maps.npz', indices=indices,
                        **{method: torch.stack(values).numpy() for method, values in maps.items()})
    pd.DataFrame(controls).to_csv(output / 'occlusion_control.csv', index=False)
    save_json(output / 'samples.json', {f'{split}_indices': indices})
    save_json(output / 'attribution.json', {
        'checkpoint': str(path), 'epoch': checkpoint['epoch'], 'device': str(device),
        'split': split, 'target': 'predicted_logit', 'image_size': config.image_size, 'cases': cases,
        'saliency': {'raw': 'signed_gradient', 'display': 'channel_mean_of_absolute_gradients',
                     'display_quantile': SALIENCY_QUANTILE},
        'gradcam': {'layer': 'extractor.layer4', 'raw_shape': [7, 7], 'relu_attributions': True,
                    'resize': 'bilinear'},
        'occlusion': {'window': [3, WINDOW, WINDOW], 'strides': [3, STEP, STEP],
                      'normalized_baseline': BASELINE, 'perturbations_per_eval': PERTURBATIONS_PER_EVAL,
                      'display': 'channel_mean_of_signed_logit_deltas'},
    })
    return output
