from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module, metadata
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils.cli import main as utils_main


def invoke(main, arguments):
    with patch('sys.argv', ['command', *arguments]), \
         redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        main()


class CommandTests(unittest.TestCase):
    def test_entrypoints_are_only_grouped_commands(self):
        entries = {entry.name: entry.value for entry in
                   metadata.distribution('sieci-neuron').entry_points
                   if entry.group == 'console_scripts'}
        expected_names = ['lista1', 'lista2', 'lista3', 'lista4', 'lista5', 'lista6', 'utils']
        self.assertEqual(entries, {name: f'{name}.cli:main' for name in expected_names})

    def test_commands_dispatch_without_training(self):
        cases = [
            ('lista1', ['plots'], 'lista1.data_exploration.main', {}),
            ('lista1', ['classify'], 'lista1.classify.classify', {}),
            ('lista2', ['tests'], 'lista2.run_test.main', {}),
            ('lista2', ['compare_gaussian_nb', '--alfa=0.1', '--epochs=3', '--output-dir=out'],
             'lista2.compare_gaussian_nb.main', {'alfa': 0.1, 'epochs': 3, 'output_dir': 'out'}),
            ('lista2', ['summary_barplots', 'summary.csv', '--full-scale', '--exclude-baseline'],
             'lista2.summary_barplots.main', {'output_dir': None, 'full_scale': True,
                                             'exclude_baseline': True}),
            ('lista3', ['tests', '--epochs=3', '--seed=7', '--metric-interval=2',
                        '--test-case=test_case2', '--output-dir=out'],
             'lista3.run_test.main', {'epochs': 3, 'seed': 7, 'metric_interval': 2,
                                      'test_case': 'test_case2', 'output_dir': 'out'}),
            ('lista4', ['comparison'], 'lista4.comparison.comparison.main', {}),
            ('lista4', ['baseline', '--epochs=2', '--device=cpu', '--output-dir=out'],
             'lista4.baseline.run_baseline.main', {'epochs': 2, 'batch_size': 128,
                 'learning_rate': 0.001, 'seed': 0, 'device': 'cpu',
                 'data_dir': None, 'output_dir': 'out'}),
            ('lista4', ['depth_seed_check'], 'lista4.comparison.depth_seed_check.main', {}),
            ('lista4', ['compare_logits'], 'lista4.comparison.compare_logits.main', {'output_dir': None}),
            ('lista4', ['compare_bce', '--data-path=data.npz', '--output-dir=diagnostics'],
             'lista4.comparison.compare_bce.main', {'data_path': 'data.npz', 'output_dir': 'diagnostics'}),
            ('lista4', ['compare_gradients'], 'lista4.comparison.compare_gradients.main', {'output_dir': None}),
            ('lista4', ['report', '--torch-dir=saved', '--output-dir=report'],
             'lista4.comparison.report.main', {'torch_dir': 'saved',
                                              'numpy_dir': 'src/lista3/results', 'output_dir': 'report'}),
        ]
        for package, arguments, target, expected in cases:
            with self.subTest(command=arguments), patch(target) as run:
                invoke(import_module(f'{package}.cli').main, arguments)
                run.assert_called_once()
                self.assertEqual(run.call_args.kwargs, expected)
                if arguments[0] == 'summary_barplots':
                    self.assertEqual(run.call_args.args, ('summary.csv',))

    def test_lista3_validation_prevents_starting_experiments(self):
        main = import_module('lista3.cli').main
        for args in [['--epochs=-1'], ['--seed=-1'], ['--metric-interval=0'],
                     ['--test-case=missing']]:
            with self.subTest(args=args), patch('lista3.run_test.run_tests') as run:
                with self.assertRaises(ValueError):
                    invoke(main, ['tests', *args])
                run.assert_not_called()

    def test_lista5_runs_only_selected_architecture_group(self):
        main = import_module('lista5.cli').main
        expected = {
            'baseline': ('cnn_baseline',),
            'channels': ('channels_16', 'channels_48'),
            'depth': ('depth_1', 'depth_5'),
            'kernels': ('kernel_1', 'kernel_5'),
        }
        for group, variant_ids in expected.items():
            with self.subTest(group=group), patch('lista5.architecture.run.run_architecture') as run:
                invoke(main, ['architecture', f'--group={group}'])
                run.assert_called_once()
                variants, groups, config = run.call_args.args
                self.assertEqual(tuple(variant.id for variant in variants), variant_ids)
                self.assertEqual(tuple(entry.id for entry in groups), (group,))
                self.assertEqual(config.seeds, (0,))

    def test_lista5_requires_known_architecture_group(self):
        main = import_module('lista5.cli').main
        for args in ([], ['--group=unknown']):
            with self.subTest(args=args), patch('lista5.architecture.run.run_architecture') as run:
                with self.assertRaisesRegex(SystemExit, 'baseline, channels, depth, kernels'):
                    invoke(main, ['architecture', *args])
                run.assert_not_called()

    def test_paths_and_booleans_reach_plotting_function(self):
        with patch('lista2.summary_barplots.plot_summary', return_value=[]) as plot:
            invoke(import_module('lista2.cli').main,
                   ['summary_barplots', 'some folder/summary.csv', '--output-dir=out',
                    '--full-scale', '--exclude-baseline=False'])
            plot.assert_called_once_with(Path('some folder/summary.csv'), Path('out'),
                                         full_scale=True, exclude_baseline=False)
        with patch('lista3.run_test.run_tests') as run:
            invoke(import_module('lista3.cli').main, ['tests', '--output-dir=out'])
            self.assertEqual(run.call_args.kwargs['output_dir'], Path('out'))

    def test_utils_keeps_latest_and_all_flag_deletes_remaining_subdirectories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, timestamp in [('older', 100), ('latest', 200)]:
                folder = root / name
                folder.mkdir()
                (folder / 'plot.png').write_text('placeholder')
                os.utime(folder, (timestamp, timestamp))
            (root / 'keep.txt').write_text('keep')
            invoke(utils_main, ['clear_plots', tmp])
            self.assertFalse((root / 'older').exists())
            self.assertTrue((root / 'latest').exists())
            invoke(utils_main, ['clear_plots', f'--plots-path={tmp}', '--all'])
            self.assertEqual(list(root.iterdir()), [root / 'keep.txt'])
            invoke(utils_main, ['clear_plots', tmp])
            invoke(utils_main, ['clear_plots', str(root / 'missing')])

    def test_utils_rejects_two_paths_without_deleting_anything(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / 'keep').mkdir()
            with self.assertRaises(ValueError):
                invoke(utils_main, ['clear_plots', tmp, f'--plots-path={tmp}', '--all'])
            self.assertTrue((Path(tmp) / 'keep').is_dir())


if __name__ == '__main__':
    unittest.main()
