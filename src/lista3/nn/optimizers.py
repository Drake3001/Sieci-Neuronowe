"""Parameter updates independent of gradient calculation and batch size."""

from abc import ABC, abstractmethod

import numpy as np

from .layer import Layer


class Optimizer(ABC):
    @abstractmethod
    def step(self, layers: list[Layer], learning_rate: float) -> None:
        """Update all parameters once using gradients from the latest backward."""


class GradientDescent(Optimizer):
    def step(self, layers: list[Layer], learning_rate: float) -> None:
        for layer in layers:
            layer.weights = layer.weights - learning_rate * layer.grad_weights
            layer.biases = layer.biases - learning_rate * layer.grad_biases


class Adam(Optimizer):
    """Standard Adam. Create a fresh instance for every model/training run."""

    def __init__(self, *, beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8):
        for name, value in (("beta1", beta1), ("beta2", beta2)):
            if isinstance(value, bool) or not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if isinstance(epsilon, bool) or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0
        self.moments = {}

    def step(self, layers: list[Layer], learning_rate: float) -> None:
        self.t += 1
        correction1 = 1 - self.beta1 ** self.t
        correction2 = 1 - self.beta2 ** self.t
        for index, layer in enumerate(layers):
            for name in ("weights", "biases"):
                parameter = getattr(layer, name)
                gradient = getattr(layer, f"grad_{name}")
                key = (index, name)
                if key not in self.moments:
                    self.moments[key] = (np.zeros_like(parameter), np.zeros_like(parameter))
                first, second = self.moments[key]
                first = self.beta1 * first + (1 - self.beta1) * gradient
                second = self.beta2 * second + (1 - self.beta2) * gradient ** 2
                self.moments[key] = (first, second)
                update = (first / correction1) / (np.sqrt(second / correction2) + self.epsilon)
                setattr(layer, name, parameter - learning_rate * update)
