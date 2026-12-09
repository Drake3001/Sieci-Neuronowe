import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from lista6.data import NamesDataset, create_loaders
from lista6.data.prepare import HEADER, prepare_data
from lista6.data.tokenizer import EOS, VOCAB
from lista6.model import NameTransformer
from lista6.training import train_models
from lista6.training.train import _evaluate


class TrainingTests(unittest.TestCase):
    def test_metrics_count_tokens_including_eos_and_excluding_padding(self):
        class PredictEnd(nn.Module):
            def forward(self, input_ids):
                logits = torch.zeros((*input_ids.shape, len(VOCAB)))
                logits[..., EOS] = 2.0
                return logits

        dataset = NamesDataset(['a', 'al', 'albert'], max_name_length=6)
        loader = DataLoader(dataset, batch_size=2)

        metrics = _evaluate(PredictEnd(), loader, torch.device('cpu'))

        total_targets = 12  # Nine letters and three end-of-sequence tokens.
        normalizer = math.exp(2) + len(VOCAB) - 1
        expected_loss = math.log(normalizer) - 2 * 3 / total_targets
        self.assertAlmostEqual(metrics['loss'], expected_loss, places=6)
        self.assertAlmostEqual(metrics['perplexity'], math.exp(expected_loss), places=5)
        self.assertAlmostEqual(metrics['accuracy'], 3 / total_targets)

    def test_two_variants_save_history_and_reloadable_best_and_last_weights(self):
        names = ['ada', 'ala', 'alba', 'aneta', 'anna', 'bartek', 'ewa', 'jan', 'ola', 'ula']
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / 'raw'
            raw.mkdir()
            with (raw / 'PL.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(HEADER)
                writer.writerows((name, '', '', 'PL') for name in names)
            data_dir = prepare_data(raw, countries=('PL',), output_dir=root / 'processed')

            run = train_models(
                {
                    'small': {'num_layers': 1, 'epochs': 2, 'batch_size': 3},
                    'wide': {'d_model': 16, 'epochs': 1, 'batch_size': 3},
                },
                data_dir=data_dir,
                output_dir=root / 'results',
                device='cpu',
            )
            config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
            loaders, manifest = create_loaders(data_dir, batch_size=3)
            self.assertEqual({path.name for path in run.iterdir()}, {'config.json', 'small', 'wide'})

            for name, options in config['models'].items():
                with self.subTest(name=name):
                    folder = run / name
                    with (folder / 'history.csv').open(encoding='utf-8', newline='') as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual([int(row['epoch']) for row in rows], list(range(1, options['epochs'] + 1)))
                    for row in rows:
                        for split in ('train', 'validation'):
                            loss = float(row[f'{split}_loss'])
                            self.assertAlmostEqual(float(row[f'{split}_perplexity']), math.exp(loss))
                            self.assertTrue(0 <= float(row[f'{split}_accuracy']) <= 1)

                    best = min(rows, key=lambda row: float(row['validation_perplexity']))
                    for filename, row in (('best_model.pt', best), ('last_model.pt', rows[-1])):
                        checkpoint = torch.load(folder / filename, map_location='cpu', weights_only=True)
                        self.assertEqual(checkpoint['epoch'], int(row['epoch']))
                        self.assertEqual(checkpoint['validation_perplexity'], float(row['validation_perplexity']))
                        self.assertEqual(checkpoint['model_config']['d_model'], options['d_model'])
                        self.assertEqual(checkpoint['model_config']['max_sequence_length'],
                                         manifest['config']['sequence_length'])
                        model = NameTransformer(**checkpoint['model_config'])
                        model.load_state_dict(checkpoint['state_dict'])
                        metrics = _evaluate(model, loaders['validation'], torch.device('cpu'))
                        self.assertAlmostEqual(metrics['loss'], float(row['validation_loss']))

    def test_invalid_variant_names_and_options_are_rejected_before_creating_run(self):
        declarations = ({'../outside': {}}, {'model': {'epoch': 1}}, {'model': {'epochs': 0}})
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / 'results'
            for models in declarations:
                with self.subTest(models=models), self.assertRaises(ValueError):
                    train_models(models, data_dir='unused', output_dir=output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
