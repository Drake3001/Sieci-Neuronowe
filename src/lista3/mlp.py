import numpy as np

from .layer import Layer


class MLP:
    """Full-batch gradient descent using single-sample layers.

    Samples are columns. Loss derivatives passed to backward must not already
    be averaged over samples: backward applies that averaging itself.
    """

    def __init__(self, layers: list[Layer]):
        if not layers:
            raise ValueError("MLP requires at least one layer")
        self.layers = list(layers)
        activation_ids = set()
        for index, layer in enumerate(self.layers):
            if index and self.layers[index - 1].neuron_ct != layer.feature_ct:
                raise ValueError("Adjacent layer dimensions must match")
            for activation in layer.activations:
                if id(activation) in activation_ids:
                    raise ValueError("Each neuron requires its own activation instance")
                activation_ids.add(id(activation))
        self._batch_x = None
        self._gradients_ready = False

    def _forward_sample(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Return predictions of shape (output_neurons, sample_count)."""
        self._batch_x = None
        self._gradients_ready = False
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != self.layers[0].feature_ct:
            raise ValueError("X must have shape (input_features, sample_count)")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one sample")
        batch_x = X.copy()
        predictions = np.concatenate(
            [self._forward_sample(batch_x[:, i:i + 1]) for i in range(X.shape[1])],
            axis=1,
        )
        self._batch_x = batch_x
        return predictions

    def backward(self, derivative_y: np.ndarray) -> np.ndarray:
        """Store mean parameter gradients and return mean-loss input gradients.

        derivative_y[:, i] is the derivative of sample i's loss, without
        division by sample_count. Each layer's get_grad() exposes the resulting
        averaged gradients after this call.
        """
        self._gradients_ready = False
        if self._batch_x is None:
            raise RuntimeError("Call forward before backward")
        derivative_y = np.asarray(derivative_y, dtype=float)
        sample_count = self._batch_x.shape[1]
        if derivative_y.shape != (self.layers[-1].neuron_ct, sample_count):
            raise ValueError("Loss derivatives must match the prediction shape")

        weight_sums = [np.zeros_like(layer.weights, dtype=float) for layer in self.layers]
        bias_sums = [np.zeros_like(layer.biases, dtype=float) for layer in self.layers]
        derivative_x = np.empty_like(self._batch_x)
        for i in range(sample_count):
            # Layer and activation caches only retain the latest sample.
            self._forward_sample(self._batch_x[:, i:i + 1])
            gradient = derivative_y[:, i:i + 1]
            for j in reversed(range(len(self.layers))):
                layer = self.layers[j]
                gradient = layer.backward(gradient)
                grad_weights, grad_biases = layer.get_grad()
                weight_sums[j] += grad_weights
                bias_sums[j] += grad_biases
            derivative_x[:, i:i + 1] = gradient / sample_count

        for layer, weights, biases in zip(self.layers, weight_sums, bias_sums):
            layer.grad_weights = weights / sample_count
            layer.grad_biases = biases / sample_count
        self._gradients_ready = True
        return derivative_x

    def step(self, learning_rate: float) -> None:
        """Apply one full-batch update, consuming the stored gradients."""
        if not np.isscalar(learning_rate) or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive scalar")
        if not self._gradients_ready:
            raise RuntimeError("Call backward before each step")
        for layer in self.layers:
            layer.weights = layer.weights - learning_rate * layer.grad_weights
            layer.biases = layer.biases - learning_rate * layer.grad_biases
        self._gradients_ready = False
        self._batch_x = None
