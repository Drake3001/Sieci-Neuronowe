"""Exercise both pretrained adapters offline on a small real CIFAR-10 batch."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from lista4.shared import evaluate, train_one_epoch
from .assets import DATA_DIR, WEIGHTS, WEIGHTS_DIR, local_weight
from .models import IMAGE_SIZES, build_classifier
from .run import TransferConfig, load_cifar, make_optimizer, restore_checkpoint, save_checkpoint


def run_smoke(*, data_dir=None, weights_dir=None):
    device = torch.device('cpu')
    criterion = nn.CrossEntropyLoss()
    weights = {model: local_weight(model, Path(weights_dir or WEIGHTS_DIR)) for model in WEIGHTS}
    with TemporaryDirectory(prefix='lista5-transfer-smoke-') as temporary:
        checkpoint_path = Path(temporary) / 'smoke.pt'
        for image_size in IMAGE_SIZES:
            data = load_cifar(Path(data_dir or DATA_DIR), train=True, image_size=image_size)
            loader = DataLoader(Subset(data, [0, 1]), batch_size=2)
            images, _ = next(iter(loader))
            for model_id, path in weights.items():
                config = TransferConfig(model=model_id, image_size=image_size, epochs=1,
                                        batch_size=2, seed=0, split_seed=0, frozen_epochs=1,
                                        head_lr=1e-3)
                torch.manual_seed(config.seed)
                model = build_classifier(model_id, config.head_hidden_size, path)
                model.freeze_extractor(True)
                frozen = {name: tensor.clone() for name, tensor in
                          model.extractor.state_dict().items()}
                initial_head = [parameter.detach().clone() for parameter in model.head.parameters()]
                train_one_epoch(loader, model, criterion, make_optimizer(model, config))
                if model.extractor.training or any(
                        not torch.equal(tensor, frozen[name])
                        for name, tensor in model.extractor.state_dict().items()):
                    raise RuntimeError(f'Zmienił się zamrożony ekstraktor {model_id}')
                if all(torch.equal(before, after) for before, after in
                       zip(initial_head, model.head.parameters(), strict=True)):
                    raise RuntimeError(f'Głowa {model_id} nie została zaktualizowana')

                model.eval()
                with torch.inference_mode():
                    expected = model(images)
                if expected.shape != (len(images), 10) or not torch.isfinite(expected).all():
                    raise RuntimeError(f'Nieprawidłowe logity {model_id} przy {image_size}×{image_size}')
                metrics = evaluate(model, loader, criterion, task='multiclass')
                save_checkpoint(checkpoint_path, {'training': asdict(config)}, model, 1, metrics.loss)
                _, _, restored = restore_checkpoint(checkpoint_path, device)
                with torch.inference_mode():
                    torch.testing.assert_close(restored(images), expected, rtol=0, atol=0)
                print(f'{model_id} {image_size}×{image_size}: OK', flush=True)
