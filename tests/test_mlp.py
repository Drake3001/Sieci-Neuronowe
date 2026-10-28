import unittest

import numpy as np

from lista3.activation import Identity, Relu
from lista3.layer import Layer
from lista3.loss import BCEWithLogits
from lista3.mlp import MLP


def build_model(widths):
    rng = np.random.default_rng(7)
    return MLP([
        Layer(output_count, input_count,
              rng.normal(0, 0.2, (output_count, input_count)),
              rng.normal(0, 0.1, (output_count, 1)),
              Identity() if index == len(widths) - 2 else Relu())
        for index, (input_count, output_count) in enumerate(zip(widths, widths[1:]))
    ])


class MLPTests(unittest.TestCase):
    def test_batch_matches_individual_samples(self):
        rng = np.random.default_rng(42)
        for sample_count in (1, 6):
            with self.subTest(sample_count=sample_count):
                model = build_model([3, 5, 4, 1])
                x = rng.normal(size=(3, sample_count))
                upstream = rng.normal(size=(1, sample_count))
                batch_output = model.forward(x)
                batch_dx = model.backward(upstream)
                batch_grads = [(l.grad_weights.copy(), l.grad_biases.copy())
                               for l in model.layers]
                outputs, input_grads, parameter_grads = [], [], []
                for i in range(sample_count):
                    outputs.append(model.forward(x[:, i:i + 1]))
                    input_grads.append(model.backward(upstream[:, i:i + 1]))
                    parameter_grads.append([(l.grad_weights.copy(), l.grad_biases.copy())
                                           for l in model.layers])
                np.testing.assert_allclose(batch_output, np.concatenate(outputs, axis=1))
                np.testing.assert_allclose(
                    batch_dx, np.concatenate(input_grads, axis=1) / sample_count,
                    atol=1e-14,
                )
                for j, (weight_grad, bias_grad) in enumerate(batch_grads):
                    np.testing.assert_allclose(
                        weight_grad, np.mean([g[j][0] for g in parameter_grads], axis=0),
                        atol=1e-14,
                    )
                    np.testing.assert_allclose(
                        bias_grad, np.mean([g[j][1] for g in parameter_grads], axis=0),
                        atol=1e-14,
                    )

    def test_mean_loss_gradients_numerically(self):
        rng = np.random.default_rng(12)
        for widths in ([3, 1], [3, 4, 1], [3, 4, 2, 1]):
            with self.subTest(widths=widths):
                model = build_model(widths)
                x = rng.normal(size=(3, 5))
                y = np.array([[0., 1., 0., 1., 1.]])
                loss = BCEWithLogits()
                loss.forward(model.forward(x), y)
                dx = model.backward(loss.backward())
                parameters = [(x, dx)]
                for layer in model.layers:
                    parameters.extend([(layer.weights, layer.grad_weights.copy()),
                                       (layer.biases, layer.grad_biases.copy())])
                for parameter, analytical in parameters:
                    numerical = np.empty_like(parameter)
                    for index in np.ndindex(parameter.shape):
                        original = parameter[index]
                        parameter[index] = original + 1e-6
                        plus = loss.forward(model.forward(x), y)
                        parameter[index] = original - 1e-6
                        minus = loss.forward(model.forward(x), y)
                        parameter[index] = original
                        numerical[index] = (plus - minus) / 2e-6
                    np.testing.assert_allclose(analytical, numerical, atol=2e-8, rtol=1e-5)

    def test_activation_cannot_be_shared_across_layers(self):
        activation = Relu()
        with self.assertRaisesRegex(ValueError, "own activation"):
            MLP([Layer(2, 2, np.eye(2), np.zeros((2, 1)), activation),
                 Layer(2, 2, np.eye(2), np.zeros((2, 1)), activation)])

    def test_step_requires_fresh_gradients_and_new_forward(self):
        model = build_model([3, 4, 1])
        with self.assertRaises(RuntimeError):
            model.backward(np.ones((1, 2)))
        model.forward(np.ones((3, 2)))
        with self.assertRaises(RuntimeError):
            model.step(0.01)
        model.backward(np.ones((1, 2)))
        model.step(0.01)
        with self.assertRaises(RuntimeError):
            model.step(0.01)
        with self.assertRaises(RuntimeError):
            model.backward(np.ones((1, 2)))


if __name__ == "__main__":
    unittest.main()
