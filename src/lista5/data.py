"""CIFAR-10 loaders with the same preprocessing and split as the MLP baseline."""

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from lista4.baseline.run_baseline import cifar_transform, split_training_data


def load_cifar(data_dir, *, train):
    return CIFAR10(root=str(data_dir), train=train, download=True, transform=cifar_transform())


def training_split(data_dir, seed):
    data = load_cifar(data_dir, train=True)
    train, validation = split_training_data(data, seed)
    return train, validation, list(data.classes)


def training_loaders(train, validation, batch_size, seed):
    update_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    return (update_loader, DataLoader(train, batch_size=batch_size),
            DataLoader(validation, batch_size=batch_size))
