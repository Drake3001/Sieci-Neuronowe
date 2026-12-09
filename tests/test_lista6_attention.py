import math
import unittest

import torch
from torch.utils.data import DataLoader

from lista6.data import NamesDataset
from lista6.model import CausalSelfAttention, NameEmbeddings


class CausalSelfAttentionTests(unittest.TestCase):
    def test_scaled_weighted_sum_with_identity_projections(self):
        attention = CausalSelfAttention(d_model=2)
        with torch.no_grad():
            for projection in (attention.query, attention.key, attention.value):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()

        x = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
        second_weight = math.exp(4.0 / math.sqrt(2))
        normalizer = 1.0 + second_weight
        expected = torch.tensor([[
            [1.0, 0.0],
            [1.0 / normalizer, 2.0 * second_weight / normalizer],
        ]])

        torch.testing.assert_close(attention(x), expected)

    def test_future_tokens_do_not_change_prefix_output(self):
        embeddings = NameEmbeddings(d_model=8, max_sequence_length=5)
        attention = CausalSelfAttention(d_model=8)
        dataset = NamesDataset(['ala', 'alba'], max_name_length=4)
        batch = next(iter(DataLoader(dataset, batch_size=2)))

        output = attention(embeddings(batch['input_ids']))

        # Both inputs start with BOS, a, l and differ at the following positions.
        torch.testing.assert_close(output[0, :3], output[1, :3])

    def test_attention_preserves_shape_and_backpropagates_through_projections(self):
        torch.manual_seed(7)
        embeddings = NameEmbeddings(d_model=8, max_sequence_length=5)
        attention = CausalSelfAttention(d_model=8)
        dataset = NamesDataset(['ala', 'anna'], max_name_length=4)
        batch = next(iter(DataLoader(dataset, batch_size=2)))

        output = attention(embeddings(batch['input_ids']))
        self.assertEqual(output.shape, (2, 5, 8))
        output[batch['target_mask']].square().mean().backward()

        for projection in (attention.query, attention.key, attention.value):
            gradient = projection.weight.grad
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all().item())
            self.assertGreater(gradient.abs().sum().item(), 0.0)


if __name__ == '__main__':
    unittest.main()
