from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from lista6.data.tokenizer import BOS, EOS, PAD, VOCAB
from lista6.generation import generate_names
from lista6.generation.sampling import _next_token_probabilities
from lista6.model import NameTransformer


class GenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.checkpoint = Path(temporary.name) / 'best_model.pt'

    def _save_checkpoint(self, *, end_logit, capacity=4):
        config = {'d_model': 4, 'max_sequence_length': capacity, 'num_layers': 1}
        model = NameTransformer(**config)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.fill_(-20)
            for token, score in ((PAD, 40), (BOS, 30), (EOS, end_logit),
                                 (VOCAB['a'], 2), (VOCAB['b'], 1)):
                model.output.bias[token] = score
        torch.save({'model_config': config, 'state_dict': model.state_dict(), 'epoch': 1},
                   self.checkpoint)

    def test_temperature_and_top_k_control_the_sampling_distribution(self):
        logits = torch.zeros(len(VOCAB))
        best, second = VOCAB['a'], VOCAB['b']
        logits[best], logits[second] = 3, 1
        logits[[PAD, BOS, EOS]] = 10
        for temperature in (0.5, 1.0, 2.0):
            with self.subTest(temperature=temperature):
                probabilities = _next_token_probabilities(logits, temperature, 2, allow_end=False)
                self.assertEqual(probabilities.nonzero().flatten().tolist(), [best, second])
                expected = torch.tensor([3, 1], dtype=probabilities.dtype) / temperature
                torch.testing.assert_close(probabilities[[best, second]], expected.softmax(dim=0))

        cold = _next_token_probabilities(logits, 5e-324, None, allow_end=False)
        self.assertEqual(cold[best].item(), 1.0)
        unrestricted = _next_token_probabilities(logits, 1.0, 27, allow_end=False)
        self.assertEqual(unrestricted.count_nonzero().item(), 26)

    def test_top_k_one_masks_special_tokens_and_stops_at_eos(self):
        self._save_checkpoint(end_logit=5)
        self.assertEqual(generate_names(self.checkpoint, top_k=1, count=3, device='cpu'),
                         ['a', 'a', 'a'])

    def test_generation_is_bounded_by_checkpoint_capacity(self):
        self._save_checkpoint(end_logit=-20)
        self.assertEqual(generate_names(self.checkpoint, top_k=1, count=1, device='cpu'), ['aaa'])

    def test_seed_repeats_sampling(self):
        self._save_checkpoint(end_logit=0)
        options = {'top_k': 2, 'count': 16, 'seed': 123, 'device': 'cpu'}
        first = generate_names(self.checkpoint, **options)
        self.assertEqual(len(first), 16)
        self.assertGreater(len(set(first)), 1)
        self.assertEqual(first, generate_names(self.checkpoint, **options))

    def test_invalid_settings_are_rejected(self):
        for param, values in {'temperature': (0, -1, float('inf'), float('nan'), True),
                              'top_k': (0, 28, 1.5, True), 'count': (0, 1.5, True),
                              'seed': (1.5, 2**64)}.items():
            for value in values:
                with self.subTest(param=param, value=value):
                    with self.assertRaisesRegex(ValueError, param):
                        generate_names(self.checkpoint, **{param: value})

        self._save_checkpoint(end_logit=0, capacity=1)
        with self.assertRaisesRegex(ValueError, 'at least two model positions'):
            generate_names(self.checkpoint, device='cpu')
