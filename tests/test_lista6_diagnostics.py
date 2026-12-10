import unittest

import pandas as pd

from lista6.evaluation.diagnostics import _diagnostic_tables


class DiagnosticTests(unittest.TestCase):
    def test_letter_breakdowns_and_end_errors_use_consistent_denominators(self):
        tokens = pd.DataFrame([
            (0, 'ae', 0, 'a', 'e', 2.0),
            (0, 'ae', 1, 'e', 'EOS', 2.0),
            (0, 'ae', 2, 'EOS', 'EOS', 0.1),
            (1, 'a', 0, 'a', 'a', 0.3),
            (1, 'a', 1, 'EOS', 'a', 2.5),
            (2, 'e', 0, 'e', 'e', 0.5),
            (2, 'e', 1, 'EOS', 'EOS', 0.2),
        ], columns=['sample_index', 'name', 'position', 'target', 'prediction', 'target_nll'])

        tables = _diagnostic_tables(tokens)

        counts = tables['letter_confusion_counts']
        shares = tables['letter_confusion_shares']
        self.assertEqual(counts.shape, (26, 26))
        self.assertEqual(counts.loc['a', 'e'], 1)
        self.assertEqual(counts.loc['e', 'a'], 0)
        self.assertAlmostEqual(shares.loc['a', 'e'], .5)
        self.assertAlmostEqual(shares.loc['e', 'e'], 1)
        self.assertTrue(shares.loc['z'].isna().all())
        self.assertEqual(tables['letter_substitutions'].to_dict('records'),
                         [{'target': 'a', 'prediction': 'e', 'count': 1}])

        position = tables['letters_by_position']
        self.assertEqual(position['token_count'].sum(), 4)
        self.assertAlmostEqual(position.loc[0, 'accuracy'], 2 / 3)
        self.assertEqual(position.loc[1, 'accuracy'], 0)
        lengths = tables['letters_by_name_length']
        self.assertEqual(lengths['name_count'].to_dict(), {1: 2, 2: 1})
        self.assertEqual(lengths.loc[2, 'loss'], 2)

        end = tables['eos_confusion_counts']
        self.assertEqual(end.to_numpy().tolist(), [[3, 1], [1, 2]])
        self.assertEqual(end.to_numpy().sum(), len(tokens))
        metrics = tables['eos_metrics'].iloc[0]
        self.assertAlmostEqual(metrics['precision'], 2 / 3)
        self.assertAlmostEqual(metrics['recall'], 2 / 3)
