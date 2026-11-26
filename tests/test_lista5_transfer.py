from contextlib import redirect_stdout
import hashlib
from http.client import HTTPMessage
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset

from lista4.shared import MetricObject
from lista5.transfer.assets import WeightAsset, prepare_weight
from lista5.transfer.compare import compare_runs
from lista5.transfer.models import TransferClassifier
from lista5.transfer.run import TransferConfig, make_optimizer, run_evaluation, run_training


class Response(BytesIO):
    def __init__(self, body, *, status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}


class TransferTests(unittest.TestCase):
    def test_interrupted_download_honors_retry_after_and_resumes_into_cache(self):
        body = b'123456789'
        asset = WeightAsset('https://example.com/model.pth', len(body),
                            hashlib.sha256(body).hexdigest()[:8])
        headers = HTTPMessage()
        headers['Retry-After'] = '3'
        limited = HTTPError(asset.url, 429, 'Too Many Requests', headers, BytesIO())
        responses = [Response(body[:4]), limited,
                     Response(body[4:], status=206, headers={'Content-Range': 'bytes 4-8/9'})]
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            with (patch('lista5.transfer.assets.urlopen', side_effect=responses) as request,
                  patch('lista5.transfer.assets.sleep') as sleep):
                path = prepare_weight(asset, root)
                self.assertEqual(path.read_bytes(), body)
                self.assertFalse(path.with_suffix('.pth.part').exists())
                self.assertEqual(prepare_weight(asset, root), path)
            self.assertEqual([call.args[0].get_header('Range') for call in request.call_args_list],
                             [None, 'bytes=4-', 'bytes=4-'])
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 3])

    def test_full_response_replaces_partial_and_bad_checksum_is_rejected(self):
        asset = WeightAsset('https://example.com/model.pth', 3,
                            hashlib.sha256(b'abc').hexdigest()[:8])
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            path = root / asset.filename
            partial = path.with_suffix('.pth.part')
            partial.write_bytes(b'a')
            with patch('lista5.transfer.assets.urlopen', return_value=Response(b'xyz')):
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    prepare_weight(asset, root)
            self.assertFalse(path.exists())
            self.assertFalse(partial.exists())
            partial.write_bytes(b'a')
            with patch('lista5.transfer.assets.urlopen', return_value=Response(b'abc')):
                self.assertEqual(prepare_weight(asset, root).read_bytes(), b'abc')

    def test_unfreezing_updates_batchnorm_and_uses_extractor_learning_rate(self):
        model = TransferClassifier(nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)),
                                   nn.Linear(2, 10))
        config = TransferConfig('resnet18', 32, 2, 4, 0, 0, 1, .01, .001)
        optimizer = make_optimizer(model, config)
        self.assertEqual([group['lr'] for group in optimizer.param_groups], [.01, .001])
        inputs = torch.tensor([[0., 1.], [1., 0.]])
        tracked = model.extractor[1].num_batches_tracked
        model.freeze_extractor(True)
        model.train()(inputs).sum().backward()
        optimizer.step()
        self.assertEqual(tracked.item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.extractor.parameters()))
        model.freeze_extractor(False)
        optimizer.zero_grad(set_to_none=True)
        model.train()(inputs).sum().backward()
        optimizer.step()
        self.assertEqual(tracked.item(), 1)
        self.assertTrue(all(parameter.grad is not None for parameter in model.extractor.parameters()))

    def test_interrupted_training_preserves_completed_epoch_without_marking_run_complete(self):
        labels = torch.arange(100) % 10
        dataset = TensorDataset(torch.zeros(100, 2), labels)
        dataset.targets = labels.tolist()
        dataset.classes = [str(label) for label in range(10)]
        model = TransferClassifier(nn.Identity(), nn.Linear(2, 10))
        config = TransferConfig('resnet18', 32, 2, 4, 0, 0, 2, .01)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            with (patch('lista5.transfer.run.local_weight'),
                  patch('lista5.transfer.run.load_cifar', return_value=dataset),
                  patch('lista5.transfer.run.build_classifier', return_value=model),
                  patch('lista5.transfer.run.train_one_epoch', side_effect=[1., KeyboardInterrupt]),
                  patch('lista5.transfer.run.evaluate', return_value=MetricObject(loss=1.))):
                with self.assertRaises(KeyboardInterrupt):
                    run_training(config, output_dir=root, device='cpu')
            run = next(root.iterdir())
            self.assertEqual(pd.read_csv(run / 'history.csv')['epoch'].tolist(), [1])
            checkpoint = torch.load(run / 'best_model.pt', weights_only=True)
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertFalse((run / 'run_summary.json').exists())
            manifest = root / 'runs.json'
            manifest.write_text(json.dumps({'A': str(run), 'B': str(run)}))
            with self.assertRaisesRegex(ValueError, 'Brak potwierdzenia ukończenia'):
                compare_runs(manifest, variants='A,B')

    def test_evaluation_exports_predictions_and_reusable_sample_indices(self):
        classes = ['class0', 'class1', 'class2']
        targets = [0, 0, 0, 1, 1, 2]
        predictions = [1, 1, 0, 2, 1, 0]
        dataset = TensorDataset(torch.zeros(len(targets), 2), torch.tensor(targets))
        dataset.classes = classes
        config = TransferConfig('resnet18', 32, 2, 4, 0, 0, 2, .01)
        checkpoint = {'data_dir': 'local', 'classes': classes, 'epoch': 1}
        metrics = MetricObject(accuracy=2 / 6)
        with TemporaryDirectory() as directory:
            with (patch('lista5.transfer.run.restore_checkpoint',
                        return_value=(checkpoint, config, nn.Identity())),
                  patch('lista5.transfer.run.load_cifar', return_value=dataset),
                  patch('lista5.transfer.run.evaluate_with_predictions',
                        return_value=(metrics, targets, predictions)) as evaluate):
                output = run_evaluation('checkpoint.pt', output_dir=directory, device='cpu')
            evaluate.assert_called_once()
            records = pd.read_csv(output / 'predictions.csv')
            self.assertEqual(records['test_index'].tolist(), list(range(6)))
            self.assertEqual(records['correct'].mean(), metrics.accuracy)
            matrix = pd.crosstab(records['true_class'], records['predicted_class'])
            saved = pd.read_csv(output / 'confusion_matrix.csv', index_col=0)
            np.testing.assert_array_equal(matrix.loc[classes, classes], saved)
            samples = json.loads((output / 'attribution_samples.json').read_text())
            self.assertEqual(samples['test_indices'], [0, 3, 5, 2, 4])
