import numpy as np
from .activation import BaseActivation

class Layer():
    def __init__(
            self,
            neuron_ct: int,
            feature_ct: int,
            initial_weights: np.array,
            initial_biases: np.array,
            activations: list[BaseActivation], 
    ):
        self.neuron_ct: int = neuron_ct
        self.feature_ct: int = feature_ct
        self.weights: np.ndarray = initial_weights
        self.biases: np.ndarray= initial_biases
        self.activations: list[BaseActivation] = activations
        self._validate()

    def _validate(self)->None:
        if self.biases.shape != (self.neuron_ct, 1):
            raise(ValueError("Initial biases must be an Numpy Array with shape neuron_ct x 1"))
        if self.weights.shape != (self.neuron_ct, self.feature_ct):
            raise(ValueError("Initial weights must be an Numpy Array with shape neuron_ct x feature_ct"))
        if len(self.activations) != self.neuron_ct:
            raise(ValueError("Activation functions must match the count of neurons in a given layer"))

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.shape != (self.feature_ct, 1):
           raise ValueError("Invalid input shape")
        self.cache_x = x.copy()
        z = self.weights @ x + self.biases
        result = np.empty_like(z)
        for i, activation in enumerate(self.activations):
            result[i:i+1] = activation.forward(z[i:i+1])

        return result

    def backward(self, derivative_y):
        if derivative_y.shape != (self.neuron_ct, 1):
            raise ValueError("Invalid gradient shape")
        delta = np.empty_like(derivative_y)

        for i, activation in enumerate(self.activations, 0):
            delta[i:i+1] = activation.backward(
                derivative_y[i:i+1]
            )
        self.grad_weights = delta @ self.cache_x.T
        self.grad_biases = delta.copy()
        derivative_x = self.weights.T @ delta
        return derivative_x

    def get_grad(self)->tuple[np.ndarray, np.ndarray]:
        return (self.grad_weights, self.grad_biases)