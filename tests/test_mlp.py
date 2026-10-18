import copy
import unittest

import numpy as np
from numpy.testing import assert_allclose

from lista3.activation import Relu
from lista3.layer import Layer
from lista3.mlp import MLP


def make_model():
    return MLP([
        Layer(2, 2, np.array([[0.4, -0.2], [-0.3, 0.5]]),
              np.array([[0.3], [0.2]]), [Relu(), Relu()]),
        Layer(1, 2, np.array([[0.6, 0.7]]), np.array([[0.1]]), [Relu()]),
    ])


class MLPTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        # Includes active and inactive neurons, away from ReLU's zero boundary.
        self.x = np.array([[1., -2., 0.5], [0.5, 1., -1.]])
        self.target = np.array([[0.2, 0.4, 0.8]])

    def test_predictions_gradients_and_update_match_individual_samples(self):
        for count in (1, 3):
            with self.subTest(sample_count=count):
                model = make_model()
                reference = copy.deepcopy(model.layers)
                x = self.x[:, :count]
                predictions = []
                weights = [np.zeros_like(layer.weights) for layer in reference]
                biases = [np.zeros_like(layer.biases) for layer in reference]
                input_gradients = []
                for i in range(count):
                    y = x[:, i:i + 1]
                    for layer in reference:
                        y = layer.forward(y)
                    predictions.append(y)
                    gradient = y - self.target[:, i:i + 1]
                    for j in reversed(range(len(reference))):
                        gradient = reference[j].backward(gradient)
                        dw, db = reference[j].get_grad()
                        weights[j] += dw / count
                        biases[j] += db / count
                    input_gradients.append(gradient / count)

                y = model.forward(x)
                assert_allclose(y, np.concatenate(predictions, axis=1))
                dx = model.backward(y - self.target[:, :count])
                assert_allclose(dx, np.concatenate(input_gradients, axis=1))
                for j, layer in enumerate(model.layers):
                    assert_allclose(layer.grad_weights, weights[j])
                    assert_allclose(layer.grad_biases, biases[j])
                model.step(0.1)
                for j, layer in enumerate(model.layers):
                    assert_allclose(layer.weights, reference[j].weights - 0.1 * weights[j])
                    assert_allclose(layer.biases, reference[j].biases - 0.1 * biases[j])

    def test_numerical_parameter_and_input_gradients(self):
        y = self.model.forward(self.x)
        dx = self.model.backward(y - self.target)
        arrays = [(self.x, dx)]
        for layer in self.model.layers:
            arrays.extend([(layer.weights, layer.grad_weights.copy()),
                           (layer.biases, layer.grad_biases.copy())])

        def loss():
            residual = self.model.forward(self.x) - self.target
            return 0.5 * np.sum(residual ** 2) / self.x.shape[1]

        epsilon = 1e-6
        for values, expected in arrays:
            numerical = np.empty_like(values)
            for index in np.ndindex(values.shape):
                original = values[index]
                values[index] = original + epsilon
                plus = loss()
                values[index] = original - epsilon
                minus = loss()
                values[index] = original
                numerical[index] = (plus - minus) / (2 * epsilon)
            assert_allclose(expected, numerical, rtol=1e-5, atol=1e-8)

    def test_forward_copies_inputs(self):
        baseline = copy.deepcopy(self.model)
        y = self.model.forward(self.x)
        baseline.forward(self.x)
        self.x[:] = 100
        assert_allclose(self.model.backward(y), baseline.backward(y))

    def test_validation_and_gradient_lifecycle(self):
        with self.assertRaises(ValueError):
            MLP([])
        with self.assertRaises(ValueError):
            MLP(list(reversed(self.model.layers)))
        shared = Relu()
        with self.assertRaises(ValueError):
            MLP([Layer(2, 2, np.eye(2), np.zeros((2, 1)), [shared, shared])])
        with self.assertRaises(ValueError):
            MLP([Layer(1, 1, np.ones((1, 1)), np.zeros((1, 1)), [shared]),
                 Layer(1, 1, np.ones((1, 1)), np.zeros((1, 1)), [shared])])
        for invalid in (np.zeros((2, 0)), np.zeros((3, 2)), np.zeros(2)):
            with self.assertRaises(ValueError):
                self.model.forward(invalid)
        with self.assertRaises(RuntimeError):
            self.model.backward(np.ones((1, 3)))
        with self.assertRaises(RuntimeError):
            self.model.step(0.1)
        y = self.model.forward(self.x)
        with self.assertRaises(ValueError):
            self.model.backward(np.ones((3, 1)))
        self.model.backward(y)
        for rate in (0, -1, float('nan'), float('inf'), [0.1]):
            with self.assertRaises(ValueError):
                self.model.step(rate)
        self.model.step(0.1)
        with self.assertRaises(RuntimeError):
            self.model.step(0.1)
        with self.assertRaises(RuntimeError):
            self.model.backward(y)
        y = self.model.forward(self.x)
        self.model.backward(y)
        self.model.forward(self.x)
        with self.assertRaises(RuntimeError):
            self.model.step(0.1)

    def test_full_batch_training_reduces_loss(self):
        model = MLP([Layer(1, 1, np.array([[0.2]]), np.array([[0.1]]), [Relu()])])
        x = np.array([[1., 2., 3.]])
        target = 2 * x + 1
        initial_loss = np.mean((model.forward(x) - target) ** 2)
        for _ in range(200):
            y = model.forward(x)
            model.backward(y - target)
            model.step(0.1)
        self.assertLess(np.mean((model.forward(x) - target) ** 2), initial_loss / 1000)


if __name__ == '__main__':
    unittest.main()
