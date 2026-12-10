from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import random
from string import ascii_lowercase
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from lista6.data import load_datasets
from lista6.data.datasets import NamesDataset
from lista6.data.prepare import HEADER, prepare_data
from lista6.data.tokenizer import EOS, PAD, VOCAB
from lista6.generation import generate_names
from lista6.model import NameTransformer
from lista6.training.dpo import (_checkpoint_score, _encode_pairs, _run_pair_epoch,
                                 _shuffled_indices, dpo_losses, sequence_log_probs, train_dpo)
from lista6.training.preferences import country_groups, match_pairs, pair_rows, prefer_country_count


def _read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        raw = self.root / 'raw'
        raw.mkdir()
        self.source = raw / 'names.csv'
        with self.source.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            for suffix in ascii_lowercase:
                writer.writerows((prefix + suffix, '', '', code)
                                 for prefix, code in (('pa', 'PL'), ('de', 'DE'), ('łi', 'PL'), ('li', 'DE')))
        self.data_dir = prepare_data(raw, countries=('PL', 'DE'), output_dir=self.root / 'processed',
                                     max_name_length=4)

    def test_existing_splits_and_source_country_membership(self):
        datasets, manifest = load_datasets(self.data_dir)
        groups = country_groups(datasets, manifest, 'PL')
        expected = {'pa': 'country_only', 'de': 'other', 'li': 'shared'}
        for split, dataset in datasets.items():
            self.assertEqual(groups[split], [expected[name[:2]] for name in dataset.names])
        self.source.write_bytes(self.source.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            country_groups(datasets, manifest, 'PL')

    def test_length_matching_and_reproducible_label_orientation(self):
        names = NamesDataset(['ala', 'ola', 'dave', 'bob', 'tom', 'carl', 'fred', 'mia'])
        groups = ['country_only'] * 3 + ['other'] * 4 + ['shared']
        pairs = match_pairs(names, groups, random.Random(42))
        self.assertEqual(pairs, match_pairs(names, groups, random.Random(42)))
        self.assertEqual(len(pairs), 3)
        self.assertEqual(len({name for pair in pairs for name in pair}), 6)
        self.assertTrue(all(len(country) == len(other) for country, other in pairs))
        self.assertEqual(prefer_country_count(0.75, 2), 2)
        low, high = (list(pair_rows(pairs, wins)) for wins in (2, 3))
        self.assertEqual([row['country_name'] for row in low], [row['country_name'] for row in high])
        self.assertEqual(sum(row['country_name'] == row['chosen'] for row in low), 2)
        self.assertEqual(sum(row['country_name'] == row['chosen'] for row in high), 3)

    def test_run_writes_histories_and_compatible_checkpoints(self):
        config = {'d_model': 4, 'max_sequence_length': 5, 'num_layers': 1}
        checkpoint = self.root / 'baseline.pt'
        torch.save({'model_config': config, 'state_dict': NameTransformer(**config).state_dict(),
                    'epoch': 3}, checkpoint)
        run = train_dpo(self.data_dir, checkpoint, probabilities='0.60,0.90', epochs=1,
                        batch_size=8, device='cpu', output_dir=self.root / 'runs')
        datasets, _ = load_datasets(self.data_dir)
        settings = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        baseline_rows, train_pairs = [], []
        for variant in settings['variants']:
            directory = run / variant['directory']
            baseline, trained = _read_csv(directory / 'history.csv')
            self.assertEqual((baseline['epoch'], trained['epoch']), ('0', '1'))
            self.assertEqual(float(baseline['validation_dpo_loss']), math.log(2))
            names = datasets['test'].names
            for group, subset in (
                ('all', names), ('country_only', [name for name in names if name.startswith('pa')]),
                ('other', [name for name in names if name.startswith('de')]),
            ):
                self.assertEqual(int(trained[f'test_{group}_name_count']), len(subset))
                self.assertEqual(int(trained[f'test_{group}_token_count']),
                                 sum(len(name) + 1 for name in subset))
                self.assertAlmostEqual(float(trained[f'test_{group}_perplexity']),
                                       math.exp(float(trained[f'test_{group}_cross_entropy'])))
            for split in ('train', 'validation'):
                pairs = _read_csv(directory / f'{split}_pairs.csv')
                self.assertTrue({name for row in pairs for name in (row['chosen'], row['rejected'])}
                                <= set(datasets[split].names))
                self.assertEqual(sum(row['country_name'] == row['chosen'] for row in pairs),
                                 variant['splits'][split]['country_wins'])
                if split == 'train':
                    train_pairs.append([(row['country_name'], row['other_name']) for row in pairs])
            self.assertTrue((directory / 'last_model.pt').is_file())
            self.assertEqual(len(generate_names(directory / 'best_model.pt', count=2, device='cpu')), 2)
            baseline_rows.append(baseline)
        self.assertEqual(*baseline_rows)
        self.assertEqual(*train_pairs)
        self.assertTrue((run / 'plots' / 'perplexity.png').is_file())
        self.assertTrue((run / 'plots' / 'cross_entropy.png').is_file())
        self.assertTrue((run / 'plots' / 'p0.6' / 'perplexity.png').is_file())
        self.assertTrue((run / 'plots' / 'p0.9' / 'perplexity.png').is_file())

    def test_fixed_steps_use_nested_pools_and_select_baseline_or_earliest_best(self):
        config = {'d_model': 4, 'max_sequence_length': 5, 'num_layers': 1}
        checkpoint = self.root / 'baseline.pt'
        torch.save({'model_config': config, 'state_dict': NameTransformer(**config).state_dict(),
                    'epoch': 3}, checkpoint)
        baseline = {'validation_perplexity': 10, 'validation_country_only_perplexity': 12}
        above_limit = {'validation_perplexity': 11, 'validation_country_only_perplexity': 9}
        below_limit = {'validation_perplexity': 10.4, 'validation_country_only_perplexity': 9}
        metrics = [baseline, above_limit, above_limit, below_limit, below_limit]
        with patch('lista6.training.dpo._validation_metrics', side_effect=metrics):
            run = train_dpo(self.data_dir, checkpoint, probabilities=0.75, batch_size=4,
                            pair_sizes='3,all', max_steps=3, eval_every_steps=2,
                            max_validation_perplexity_increase=0.05, generation_count=7,
                            device='cpu', output_dir=self.root / 'steps')
        settings = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        small, large = (run / variant['directory'] for variant in settings['variants'])
        self.assertEqual(_read_csv(small / 'train_pairs.csv'), _read_csv(large / 'train_pairs.csv')[:3])
        self.assertEqual(_read_csv(small / 'validation_pairs.csv'), _read_csv(large / 'validation_pairs.csv'))
        for directory in (small, large):
            self.assertEqual([row['step'] for row in _read_csv(directory / 'history.csv')], ['0', '2', '3'])
        summary = _read_csv(run / 'summary.csv')
        self.assertEqual([row['step'] for row in summary], ['0', '0', '2'])
        self.assertEqual([row['generated_count'] for row in summary], ['7', '7', '7'])
        self.assertFalse((run / 'plots' / 'p0.75').exists())
        for variant in settings['variants']:
            size = variant['splits']['train']['pair_count']
            plots = run / 'plots' / f'pairs_{size}' / 'p0.75'
            self.assertTrue((plots / 'perplexity.pdf').is_file())
            for group in ('all', 'country_only', 'other'):
                self.assertTrue((plots / group / 'cross_entropy.png').is_file())
                self.assertTrue((plots / group / 'perplexity.pdf').is_file())
        indices = _shuffled_indices(3, seed=42)
        self.assertEqual([sorted(next(indices) for _ in range(3)) for _ in range(2)], [[0, 1, 2]] * 2)


class DpoLossTests(unittest.TestCase):
    def test_checkpoint_score_enforces_total_validation_limit(self):
        baseline = {'validation_perplexity': 10}
        below_limit = {'validation_perplexity': 10.5, 'validation_country_only_perplexity': 8}
        self.assertEqual(_checkpoint_score(below_limit, baseline, 0.05), 8)
        self.assertEqual(_checkpoint_score({**below_limit, 'validation_perplexity': 10.51},
                                          baseline, 0.05), math.inf)

    def test_sequence_scores_include_eos_and_exclude_pad(self):
        logits = torch.zeros(1, 3, len(VOCAB))
        logits[0, 1, EOS] = 4
        logits[0, 2, PAD] = 99
        targets = torch.tensor([[VOCAB['a'], EOS, PAD]])
        expected = logits.log_softmax(dim=-1)[0]
        torch.testing.assert_close(sequence_log_probs(logits, targets)[0],
                                   expected[0, VOCAB['a']] + expected[1, EOS])

    def test_learning_updates_only_the_policy(self):
        reference = NameTransformer(4, 5, num_layers=1).eval().requires_grad_(False)
        policy = deepcopy(reference).requires_grad_(True)
        pair = ('ala', 'bob')
        inputs, targets, margin = _encode_pairs(reference, [pair], 4, 1, 'cpu')
        orientation = torch.ones(1)
        loader = DataLoader(TensorDataset(inputs, targets, margin, orientation), batch_size=1)
        self.assertAlmostEqual(_run_pair_epoch(policy, loader, 'cpu', 0.1), math.log(2))
        self.assertLess(dpo_losses(margin + 1, margin, orientation, 0.1).item(), math.log(2))
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        before = [param.detach().clone() for param in reference.parameters()]
        _run_pair_epoch(policy, loader, 'cpu', 0.1, optimizer)
        self.assertTrue(all(param.grad is None and torch.equal(param, original)
                            for param, original in zip(reference.parameters(), before, strict=True)))
        self.assertTrue(any(not torch.equal(param, original)
                            for param, original in zip(policy.parameters(), before, strict=True)))
