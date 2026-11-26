"""Run Captum Layer GradCAM for a ResNet18 transfer checkpoint."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from captum.attr import LayerAttribution, LayerGradCam
from torch.utils.data import DataLoader, Subset

from lista5.architecture.run import new_output
from lista5.training import resolve_device
from .models import IMAGENET_MEAN, IMAGENET_STD
from .run import load_cifar, restore_checkpoint, save_json


def select_validation_samples(model, dataset, indices, device):
    """Choose cases by predictions before computing any attribution."""
    loader = DataLoader(Subset(dataset, indices[:256]), batch_size=32)
    offset = 0
    hits = []
    mistakes = {}
    with torch.inference_mode():
        for images, targets in loader:
            predictions = model(images.to(device)).argmax(dim=1).tolist()
            batch_indices = indices[offset:offset + len(targets)]
            for index, actual, predicted in zip(batch_indices, targets.tolist(), predictions,
                                                strict=True):
                if actual == predicted:
                    hits.append(index)
                else:
                    mistakes.setdefault((actual, predicted), index)
            if hits and len(mistakes) >= 2:
                return [*list(mistakes.values())[:2], hits[0]]
            offset += len(targets)
    raise ValueError('W pierwszych 256 obrazach walidacyjnych brakuje dwóch różnych pomyłek lub trafienia')


def load_attribution_samples(checkpoint_path, checkpoint, config, samples_file, data_dir):
    sample_manifest = (json.loads(Path(samples_file).read_text(encoding='utf-8'))
                       if samples_file is not None else {})
    if not isinstance(sample_manifest, dict):
        raise ValueError('Plik próbek musi być obiektem JSON z listą indeksów')
    if 'test_indices' in sample_manifest and 'validation_indices' in sample_manifest:
        raise ValueError('Plik próbek musi wskazywać jeden podział CIFAR-10')
    split = 'test' if 'test_indices' in sample_manifest else 'validation'
    index_key = f'{split}_indices'
    dataset = load_cifar(Path(data_dir or checkpoint['data_dir']), train=split == 'validation',
                         image_size=config.image_size)
    classes = checkpoint['classes']
    if list(dataset.classes) != classes:
        raise ValueError('Kolejność klas CIFAR-10 nie zgadza się z checkpointem')

    if split == 'validation':
        with np.load(checkpoint_path.parent / 'split_indices.npz') as splits:
            validation_indices = splits['validation'].tolist()
    if samples_file is None:
        indices = validation_indices
    else:
        indices = sample_manifest.get(index_key)
        if not isinstance(indices, list) or not indices or any(
                type(index) is not int or not 0 <= index < len(dataset) for index in indices):
            raise ValueError(f'{index_key} musi zawierać poprawne indeksy CIFAR-10')
        if len(set(indices)) != len(indices):
            raise ValueError('Indeksy próbek muszą być unikalne')
        if split == 'validation' and not set(indices).issubset(validation_indices):
            raise ValueError('Próbki walidacyjne muszą należeć do zapisanego podziału checkpointu')
    return split, dataset, indices


def restore_resnet_for_attribution(checkpoint_path, device):
    checkpoint, config, model = restore_checkpoint(checkpoint_path, device)
    if config.model != 'resnet18' or config.image_size != 224:
        raise ValueError('Analiza wymaga ResNet18 z wejściem 224×224 (wariant D)')
    return checkpoint, config, model


def gradcam_maps(gradcam, inputs, target):
    raw = gradcam.attribute(inputs.requires_grad_(), target=target,
                            relu_attributions=True).detach().cpu()
    if raw.shape != (1, 1, 7, 7) or not torch.isfinite(raw).all():
        raise RuntimeError('Nieprawidłowa mapa Layer GradCAM')
    upsampled = LayerAttribution.interpolate(raw, inputs.shape[-2:],
                                             interpolate_mode='bilinear')
    return raw[0, 0], upsampled[0, 0]


def run_gradcam(checkpoint_path, *, samples_file=None, data_dir=None, device='auto', output_dir=None):
    device = resolve_device(device)
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint, config, model = restore_resnet_for_attribution(checkpoint_path, device)
    split, dataset, indices = load_attribution_samples(checkpoint_path, checkpoint, config,
                                                       samples_file, data_dir)
    if samples_file is None:
        indices = select_validation_samples(model, dataset, indices, device)
    index_key = f'{split}_indices'
    classes = checkpoint['classes']

    output = new_output(output_dir or checkpoint_path.parent / 'gradcam')
    gradcam = LayerGradCam(model, model.extractor.layer4)
    cases = []
    raw_maps = []
    upsampled_maps = []
    fig, axes = plt.subplots(len(indices), 3, squeeze=False, figsize=(8.2, 2.75 * len(indices)),
                             layout='constrained')
    fig.suptitle('Layer GradCAM — ResNet18, wejście 224×224')
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    try:
        for row, index in zip(axes, indices, strict=True):
            image, actual = dataset[index]
            inputs = image.unsqueeze(0).to(device)
            with torch.no_grad():
                predicted = model(inputs).argmax(dim=1).item()
            attribution, heatmap = gradcam_maps(gradcam, inputs, predicted)
            maximum = heatmap.max().item()
            normalized = heatmap / maximum if maximum > 0 else heatmap
            rgb = (image * std + mean).clamp(0, 1).permute(1, 2, 0)
            row[0].imshow(rgb)
            row[0].set_title(f'#{index} · {classes[actual]} → {classes[predicted]}', fontsize=10)
            row[1].imshow(normalized, cmap='inferno', vmin=0, vmax=1)
            row[1].set_title('Mapa Layer GradCAM')
            row[2].imshow(rgb)
            row[2].imshow(normalized, cmap='magma', vmin=0, vmax=1, alpha=.7 * normalized.numpy())
            row[2].set_title('Mapa na obrazie')
            for ax in row:
                ax.axis('off')
            cases.append({'index': index, 'true_class': classes[actual],
                          'predicted_class': classes[predicted], 'correct': actual == predicted,
                          'target_class_index': predicted, 'max_positive_attribution': maximum})
            raw_maps.append(attribution.numpy())
            upsampled_maps.append(heatmap.numpy())
        fig.savefig(output / 'gradcam.png', dpi=240, facecolor='white')
    finally:
        plt.close(fig)

    np.savez_compressed(output / 'gradcam_maps.npz', indices=indices, raw=np.stack(raw_maps),
                        upsampled=np.stack(upsampled_maps))
    save_json(output / 'samples.json', {index_key: indices})
    save_json(output / 'gradcam.json', {
        'checkpoint': str(checkpoint_path), 'epoch': checkpoint['epoch'], 'split': split,
        'layer': 'extractor.layer4', 'target': 'predicted_logit', 'relu_attributions': True,
        'map_size': [7, 7], 'image_size': config.image_size, 'cases': cases,
    })
    return output
