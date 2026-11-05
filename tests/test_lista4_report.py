from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from lista4.comparison.report_data import (
    Case, expected_cases, match_results, read_csv, read_snapshot,
)
from lista4.comparison.report import main


def history(epochs=10000, f1=.6):
    return pd.DataFrame({
        'epoch': [0, epochs // 2, epochs], 'train_loss': [.7, .5, .3],
        'test_loss': [.7, .6, .4], 'accuracy': [.5, .6, .7],
        'f1': [.2, .4, f1], 'precision': [.3, .5, .7], 'recall': [.4, .6, .8],
    })


def write_numpy(root, case, stamp='20261029_100000_a', f1=.6, **overrides):
    directory = root / stamp
    directory.mkdir(parents=True, exist_ok=True)
    row = {
        'run_id': 'run_000', 'hidden_widths': json.dumps(case.widths),
        'normalized': case.normalized, 'requested_epochs': case.epochs,
        'completed_epochs': case.epochs, 'status': 'completed',
        'initialization': case.initialization, 'layer_initialization_stds': json.dumps(case.key[4]),
        'optimizer': case.optimizer, 'batch_size': case.batch,
        'feature_count': 25, 'train_samples': 242, 'test_samples': 61,
        'seed': 0, 'split_seed': 42, 'learning_rate': .01, 'initial_bias': 0.,
        'shuffle': case.batch < 242,
    }
    row.update(overrides)
    pd.DataFrame([row]).to_csv(directory / 'summary.csv', index=False)
    frame = history(case.epochs, f1).rename(columns={
        'train_loss': 'training_loss', 'test_loss': 'evaluation_loss',
    }).assign(run_id='run_000')
    frame.to_csv(directory / 'history.csv', index=False)
    return directory


def write_torch(root, case, *, epochs=None, f1=.7):
    path = root / case.group / f'{case.name}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = history(case.epochs if epochs is None else epochs, f1)
    frame['mean_batch_loss'] = [None, 99., 99.]
    frame.to_csv(path, index=False)
    return path


class ReportTests(unittest.TestCase):
    def test_match_uses_metadata_latest_completed_run_and_final_weight_loss(self):
        case = Case('width', 'width_25')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            numpy, torch = root / 'numpy', root / 'torch'
            write_numpy(numpy, case, stamp='20261028_100000_a', f1=.5)
            latest = write_numpy(numpy, case, stamp='20261029_100000_a', f1=.6)
            write_numpy(numpy, case, stamp='20261030_100000_a', f1=.9, seed=1)
            write_numpy(numpy, case, stamp='20261031_100000_a', f1=.9, status='failed')
            write_torch(torch, case)
            pairs, table, coverage, sources = match_results(torch, numpy)
            self.assertEqual(len(pairs), 1)
            row = table.iloc[0]
            self.assertEqual(row.numpy_source, str(latest / 'summary.csv'))
            self.assertAlmostEqual(row.delta_f1_pp, 10)
            self.assertEqual(row.torch_train_loss, .3)
            self.assertEqual(row.numpy_train_loss, .3)
            self.assertEqual(row.metadata_origin, 'historical_map')
            self.assertEqual(len(coverage), 36)
            self.assertTrue(all(len(source['sha256']) == 64 for source in sources))

    def test_missing_partial_invalid_and_unknown_files_are_reported(self):
        cases = [Case('width', 'width_6', widths=(6,)), Case('width', 'width_25'),
                 Case('width', 'width_100', widths=(100,))]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            numpy, torch = root / 'numpy', root / 'torch'
            for i, case in enumerate(cases):
                write_numpy(numpy, case, stamp=f'20261029_10000{i}_a')
            write_torch(torch, cases[0], epochs=5000)
            invalid = write_torch(torch, cases[1])
            invalid.write_text('epoch,f1\n0,\n', encoding='utf-8')
            (torch / 'unknown.csv').write_text('bad', encoding='utf-8')
            _, table, coverage, _ = match_results(torch, numpy)
            self.assertTrue(table.empty)
            states = coverage.set_index(['group', 'name']).status
            self.assertEqual(states['width', 'width_6'], 'incomplete_torch')
            self.assertEqual(states['width', 'width_25'], 'invalid_torch')
            self.assertEqual(states['width', 'width_100'], 'missing_torch')
            self.assertIn('unknown_torch', coverage.status.tolist())

    def test_epoch_budgets_and_output_initialization_cannot_be_cross_matched(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            numpy, torch = root / 'numpy', root / 'torch'
            write_numpy(numpy, Case('depth', 'depth_1'))
            case = Case('depth_30000', 'depth_1', epochs=30000)
            write_torch(torch, case)
            other = Case('initialization_output', 'normal_std_1_output_1', hidden_std=1., output_std=1.)
            write_numpy(numpy, Case('', '', hidden_std=1.), stamp='20261029_110000_a')
            write_torch(torch, other)
            _, table, coverage, _ = match_results(torch, numpy)
            self.assertTrue(table.empty)
            for group, name in [(case.group, case.name), (other.group, other.name)]:
                self.assertEqual(coverage.set_index(['group', 'name']).loc[(group, name), 'status'],
                                 'missing_numpy')

    def test_snapshot_bytes_are_not_reread_after_source_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_torch(root / 'torch', Case('width', 'width_25'))
            snapshot, _ = read_snapshot(root / 'torch', root / 'numpy')
            path.write_text('changed', encoding='utf-8')
            self.assertEqual(read_csv(snapshot, path).epoch.iloc[-1], 10000)

    def test_report_exports_partial_coverage_and_empty_input_figures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            numpy, torch = root / 'numpy', root / 'torch'
            case = Case('width', 'width_25')
            write_numpy(numpy, case)
            write_torch(torch, case)
            output = root / 'report'
            with redirect_stdout(StringIO()):
                main(str(torch), str(numpy), str(output))
            self.assertEqual(len(list((output / 'figures').glob('*.pdf'))), 4)
            self.assertEqual(len(list((output / 'figures').glob('*.png'))), 4)
            self.assertEqual(len(list((output / 'appendix').glob('*.pdf'))), 1)
            self.assertTrue((output / 'report.pdf').read_bytes().startswith(b'%PDF'))
            self.assertEqual(len(pd.read_csv(output / 'comparison.csv')), 1)
            self.assertEqual(len(pd.read_csv(output / 'coverage.csv')), 36)
            self.assertFalse((output / 'README.md').exists())
            self.assertEqual((pd.read_csv(output / 'coverage.csv').status == 'missing_torch').sum(), 35)
            with self.assertRaises(ValueError):
                main(str(torch), str(numpy), str(output))

            # A fully unpaired snapshot should also render informative empty panels.
            with patch('lista4.comparison.report._save') as save, redirect_stdout(StringIO()):
                (root / 'empty_numpy').mkdir()
                main(str(torch), str(root / 'empty_numpy'), str(root / 'empty_report'))
            self.assertEqual(save.call_count, 4)
            import matplotlib.pyplot as plt
            plt.close('all')

    def test_historical_map_matches_current_declared_group_identities(self):
        from lista4.comparison.comparison import declare_groups
        declared = {(group.name, config.name): config
                    for group in declare_groups() for config in group.runs}
        cases = expected_cases()
        self.assertEqual(len(cases), 36)
        self.assertEqual(set(declared), {(case.group, case.name) for case in cases})
        for case in cases:
            config = declared[case.group, case.name]
            self.assertEqual(case.widths, (config.hidden_width,) * config.hidden_layer_count)
            self.assertEqual(case.epochs, config.epoch_count)
            self.assertEqual(case.normalized, config.normalized)
            self.assertEqual(case.batch, config.batch_size or 242)


if __name__ == '__main__':
    unittest.main()
