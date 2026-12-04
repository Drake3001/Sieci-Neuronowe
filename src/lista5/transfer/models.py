"""TorchVision feature extractors and a CIFAR-10 classification head."""

import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, resnet18
from torchvision.transforms import InterpolationMode, v2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZES = (32, 224)
RESIZE_INTERPOLATION = InterpolationMode.BILINEAR
RESIZE_ANTIALIAS = True


def image_transform(image_size):
    steps = [v2.ToImage()]
    if image_size == 224:
        steps.append(v2.Resize((image_size, image_size),
                               interpolation=RESIZE_INTERPOLATION, antialias=RESIZE_ANTIALIAS))
    steps.extend((v2.ToDtype(torch.float32, scale=True),
                  v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)))
    return v2.Compose(steps)


class TransferClassifier(nn.Module):
    def __init__(self, extractor, head):
        super().__init__()
        self.extractor = extractor
        self.head = head
        self.extractor_frozen = False

    def freeze_extractor(self, frozen):
        self.extractor_frozen = frozen
        self.extractor.requires_grad_(not frozen)
        self.extractor.train(self.training and not frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.extractor_frozen:
            self.extractor.eval()
        return self

    def forward(self, images):
        return self.head(self.extractor(images))


def build_classifier(model_id, head_hidden_size, weights_path=None):
    if model_id == 'resnet18':
        extractor = resnet18(weights=None)
    elif model_id == 'mobilenet_v3_small':
        extractor = mobilenet_v3_small(weights=None)
    else:
        raise ValueError(f'Nieznany model: {model_id}')

    if weights_path is not None:
        extractor.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))

    if model_id == 'resnet18':
        in_features = extractor.fc.in_features
        extractor.fc = nn.Identity()
    else:
        in_features = extractor.classifier[0].in_features
        extractor.classifier = nn.Identity()

    head = nn.Linear(in_features, 10)
    if head_hidden_size is not None:
        head = nn.Sequential(nn.Linear(in_features, head_hidden_size), nn.ReLU(),
                             nn.Linear(head_hidden_size, 10))
    return TransferClassifier(extractor, head)
