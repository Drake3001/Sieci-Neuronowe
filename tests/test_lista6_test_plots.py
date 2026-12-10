from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from lista6.evaluation.plots import _normalized_confusion, plot_test_run


class TestPlotTests(unittest.TestCase):
    def test_confusion_normalizes_nonempty_rows_and_keeps_predicted_special_tokens(self):
        counts = pd.DataFrame(
            [[0, 0, 0, 0], [1, 0, 1, 2], [0, 0, 3, 0]],
            index=['PAD', 'EOS', 'a'],
            columns=['PAD', 'BOS', 'EOS', 'a'],
        )
        matrix = _normalized_confusion(counts)

        self.assertEqual(list(matrix.index), ['EOS', 'a'])
        self.assertEqual(list(matrix.columns), ['PAD', 'EOS', 'a'])
        self.assertEqual(list(matrix.loc['EOS']), [0.25, 0.25, 0.5])
        self.assertEqual(list(matrix.sum(axis=1)), [1, 1])

    def test_best_checkpoint_and_manual_selection_have_unique_labels(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / 'summary.csv').write_text(
                'directory,checkpoint,perplexity,accuracy\n'
                '01_baseline_best_model,first/baseline/best_model.pt,12,0.2\n'
                '02_baseline_best_model,second/baseline/best_model.pt,10,0.3\n'
                '03_wide_best_model,second/wide/best_model.pt,11,0.25\n',
                encoding='utf-8',
            )
            for name in ('01_baseline_best_model', '02_baseline_best_model', '03_wide_best_model'):
                directory = run / name
                directory.mkdir()
                (directory / 'confusion_matrix.csv').write_text('target,EOS,a\nEOS,2,1\n', encoding='utf-8')
                for filename, key in (('by_position', 'position'), ('by_name_length', 'name_length')):
                    (directory / f'{filename}.csv').write_text(
                        f'{key},token_count,perplexity,accuracy\n1,3,10,0.3\n', encoding='utf-8',
                    )

            with patch('lista6.evaluation.plots._plot_summary') as summary, \
                    patch('lista6.evaluation.plots._plot_group') as breakdown, \
                    patch('lista6.evaluation.plots._plot_confusion') as confusion:
                self.assertEqual(plot_test_run(run), run / 'plots')
                self.assertEqual([call.args[0]['label'].tolist() for call in summary.call_args_list],
                                 [['baseline [02]', 'wide', 'baseline [01]'], ['baseline'], ['baseline', 'wide']])
                self.assertEqual([call.args[2].name for call in summary.call_args_list],
                                 ['plots', '01_first', '02_second'])
                self.assertEqual([len(call.args[0]) for call in breakdown.call_args_list], [1, 1, 2, 2])
                self.assertEqual([call.args[1] for call in confusion.call_args_list],
                                 ['baseline [02]', 'baseline', 'baseline'])

                confusion.reset_mock()
                plot_test_run(run, confusion_model='01_baseline_best_model')
                self.assertEqual(confusion.call_args_list[0].args[1], 'baseline [01]')

                with self.assertRaisesRegex(ValueError, 'nieznany checkpoint'):
                    plot_test_run(run, confusion_model='missing')
