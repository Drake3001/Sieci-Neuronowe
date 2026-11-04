"""Dense layer operations for a batch of column-oriented samples."""

import numpy as np

from .activation import BaseActivation


class Layer:
    """Dense layer with samples in columns and one activation per layer."""
    def __init__(
        self,
        neuron_ct: int,
        feature_ct: int,
        initial_weights: np.ndarray,
        initial_biases: np.ndarray,
        activation: BaseActivation,
    ):
        self.neuron_ct: int = neuron_ct
        self.feature_ct: int = feature_ct
        self.weights: np.ndarray = initial_weights
        self.biases: np.ndarray = initial_biases
        self.activation = activation
        self._validate()
        self.cache_x = None

    def _validate(self) -> None:
        if self.biases.shape != (self.neuron_ct, 1):
            raise ValueError("Initial biases must have shape (neuron_ct, 1)")
        if self.weights.shape != (self.neuron_ct, self.feature_ct):
            raise ValueError("Initial weights must have shape (neuron_ct, feature_ct)")
        if not isinstance(self.activation, BaseActivation):
            raise ValueError("activation must be a BaseActivation instance")

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[0] != self.feature_ct or x.shape[1] == 0:
            raise ValueError("Input must have shape (feature_ct, sample_count), with samples")
        self.cache_x = x.copy()
        return self.activation.forward(self.weights @ self.cache_x + self.biases)

    def backward(self, derivative_y: np.ndarray) -> np.ndarray:
        """Propagate derivatives as supplied; batch averaging belongs to MLP."""
        if self.cache_x is None:
            raise RuntimeError("Call forward before backward")
        if derivative_y.shape != (self.neuron_ct, self.cache_x.shape[1]):
            raise ValueError("Invalid gradient shape")
        delta = self.activation.backward(derivative_y)
        self.grad_weights = delta @ self.cache_x.T
        self.grad_biases = delta.sum(axis=1, keepdims=True)
        return self.weights.T @ delta

    def get_grad(self) -> tuple[np.ndarray, np.ndarray]:
        return self.grad_weights, self.grad_biases
