from contextlib import redirect_stdout
import hashlib
from http.client import HTTPMessage
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import torch
from torch import nn

from lista5.transfer.assets import WeightAsset, prepare_weight
from lista5.transfer.models import TransferClassifier
from lista5.transfer.run import TransferConfig, make_optimizer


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
