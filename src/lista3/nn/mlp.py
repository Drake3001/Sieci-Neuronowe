"""Sequential MLP with vectorized forward and backward passes."""

import numpy as np

from .layer import Layer
from .optimizers import GradientDescent, Optimizer


class MLP:
    def __init__(self, layers: list[Layer]):
        if not layers:
            raise ValueError("MLP requires at least one layer")
        self.layers = list(layers)
        activation_ids = set()
        for index, layer in enumerate(self.layers):
            if index and self.layers[index - 1].neuron_ct != layer.feature_ct:
                raise ValueError("Adjacent layer dimensions must match")
            if id(layer.activation) in activation_ids:
                raise ValueError("Each layer requires its own activation instance")
            activation_ids.add(id(layer.activation))
        self._sample_count = None
        self._gradients_ready = False

    def forward(self, X: np.ndarray) -> np.ndarray:
        self._sample_count = None
        self._gradients_ready = False
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != self.layers[0].feature_ct:
            raise ValueError("X must have shape (input_features, sample_count)")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one sample")
        sample_count = X.shape[1]
        for layer in self.layers:
            X = layer.forward(X)
        self._sample_count = sample_count
        return X

    def backward(self, derivative_y: np.ndarray) -> np.ndarray:
        self._gradients_ready = False
        if self._sample_count is None:
            raise RuntimeError("Call forward before backward")
        derivative_y = np.asarray(derivative_y, dtype=float)
        sample_count = self._sample_count
        if derivative_y.shape != (self.layers[-1].neuron_ct, sample_count):
            raise ValueError("Loss derivatives must match the prediction shape")

        # BCEWithLogits supplies per-sample derivatives. Average exactly once
        # to differentiate the mean loss, then propagate through all layers.
        gradient = derivative_y / sample_count
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        self._gradients_ready = True
        return gradient

    def step(self, learning_rate: float, *, optimizer: Optimizer | None = None) -> None:
        if not np.isscalar(learning_rate) or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive scalar")
        if not self._gradients_ready:
            raise RuntimeError("Call backward before each step")
        if optimizer is not None and not isinstance(optimizer, Optimizer):
            raise ValueError("optimizer must be an Optimizer instance")
        updater = optimizer if optimizer is not None else GradientDescent()
        updater.step(self.layers, learning_rate)
        self._gradients_ready = False
        self._sample_count = None
