import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from lista6.data import load_datasets
from lista6.data.prepare import HEADER, prepare_data
from lista6.data.tokenizer import EOS, PAD, VOCAB
from lista6.evaluation import evaluate_checkpoints
from lista6.model import NameTransformer


def _read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        raw = self.root / 'raw'
        raw.mkdir()
        names = ['a', 'ada', 'ala', 'alba', 'aneta', 'anna', 'bartek', 'ewa', 'jan', 'ola', 'ula']
        with (raw / 'PL.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows((name, '', '', 'PL') for name in names)
        self.data_dir = prepare_data(raw, countries=('PL',), output_dir=self.root / 'processed')

    def _checkpoint(self, directory, preferred_token, capacity=17):
        config = {'d_model': 8, 'max_sequence_length': capacity, 'num_layers': 1}
        model = NameTransformer(**config)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.zero_()
            model.output.bias[preferred_token] = 2.0
        path = self.root / directory / 'best_model.pt'
        path.parent.mkdir()
        torch.save({'model_config': config, 'state_dict': model.state_dict(), 'epoch': 3}, path)
        return path

    def _cli(self, *args):
        return subprocess.run(
            [sys.executable, '-m', 'lista6.cli', *map(str, args)],
            capture_output=True, text=True, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1'},
        ).stdout

    def test_multiple_checkpoints_export_metrics_and_reproducible_tables(self):
        checkpoints = self._checkpoint('small', EOS), self._checkpoint('wide', PAD)
        output = self.root / 'results'
        self._cli('test', self.data_dir, *checkpoints, '--device=cpu', '--batch-size=1',
                  f'--output-dir={output}')
        run, = output.iterdir()
        summary = _read_rows(run / 'summary.csv')
        self.assertEqual([row['checkpoint'] for row in summary], [str(path) for path in checkpoints])
        self.assertEqual(len({row['directory'] for row in summary}), 2)

        datasets, _ = load_datasets(self.data_dir)
        names = datasets['test'].names
        total_targets = sum(len(name) + 1 for name in names)
        log_normalizer = math.log(math.exp(2) + len(VOCAB) - 1)
        for row, preferred in zip(summary, ('EOS', 'PAD'), strict=True):
            with self.subTest(preferred=preferred):
                folder = run / row['directory']
                predictions = _read_rows(folder / 'predictions.csv')
                self.assertEqual(len(predictions), total_targets)
                self.assertEqual(int(row['name_count']), len(names))
                for sample_index, name in enumerate(names):
                    sample = [item for item in predictions if int(item['sample_index']) == sample_index]
                    self.assertEqual([item['target'] for item in sample], [*name, 'EOS'])
                    self.assertEqual([item['prefix'] for item in sample],
                                     [name[:position] for position in range(len(name) + 1)])
                    self.assertTrue(all(item['prediction'] == preferred for item in sample))
                    self.assertAlmostEqual(float(sample[-1]['prediction_probability']),
                                           math.exp(2 - log_normalizer))

                hits = len(names) if preferred == 'EOS' else 0
                expected_loss = log_normalizer - 2 * hits / total_targets
                self.assertEqual(int(row['token_count']), total_targets)
                self.assertAlmostEqual(float(row['loss']), expected_loss, places=6)
                self.assertAlmostEqual(float(row['perplexity']), math.exp(expected_loss), places=5)
                self.assertAlmostEqual(float(row['accuracy']), hits / total_targets)
                confusion = {item['target']: item for item in _read_rows(folder / 'confusion_matrix.csv')}
                self.assertEqual(int(confusion['EOS'][preferred]), len(names))
                self.assertEqual(sum(int(item['token_count']) for item in
                                     _read_rows(folder / 'by_position.csv')), total_targets)
                self.assertEqual(sum(int(item['token_count']) for item in
                                     _read_rows(folder / 'by_name_length.csv')), total_targets)

        folder = run / summary[0]['directory']
        analysis = self.root / 'analysis'
        analysis.mkdir()
        predictions_path = shutil.copyfile(folder / 'predictions.csv', analysis / 'predictions.csv')
        self._cli('analyze', predictions_path)
        for filename in ('metrics.csv', 'confusion_matrix.csv', 'by_position.csv', 'by_name_length.csv'):
            self.assertEqual((analysis / filename).read_bytes(), (folder / filename).read_bytes())

    def test_reports_missing_checkpoint_and_incompatible_sequence_length(self):
        missing = self.root / 'missing.pt'
        with self.assertRaisesRegex(FileNotFoundError, 'missing[.]pt'):
            evaluate_checkpoints([missing], data_dir=self.data_dir, output_dir=self.root / 'results')

        short = self._checkpoint('short', EOS, capacity=2)
        with self.assertRaisesRegex(ValueError, r'short/best_model\.pt: model supports 2 positions'):
            evaluate_checkpoints([short], data_dir=self.data_dir, output_dir=self.root / 'results',
                                 device='cpu')


if __name__ == '__main__':
    unittest.main()
