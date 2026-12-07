"""Check Triton request combining without a Triton installation or model weights."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from typing import Any, cast
import unittest
from unittest.mock import patch

import numpy as np

from embeddingserver.engine import EncodedBatch, InputTooLong
from embeddingserver.settings import load_settings
from embeddingserver_triton.backend import TritonPythonModel
from embeddingserver_triton.launch import model_configuration, write_repository


class FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def validate_inputs(self, texts: list[str]) -> list[int]:
        if 'too long' in texts:
            raise InputTooLong('Input exceeds token limit')
        return [1] * len(texts)

    def encode(self, texts: list[str]) -> EncodedBatch:
        self.calls.append(texts)
        return {'vectors': [[0.0] * i + [1.0] + [0.0] * (255 - i)
                            for i in range(len(texts))], 'prompt_tokens': len(texts)}


class FakeTensor:
    def __init__(self, name: str, values: Any) -> None:
        self.name = name
        self.values = np.asarray(values)

    def as_numpy(self) -> Any:
        return self.values


class FakeError:
    INVALID_ARG = 1
    INTERNAL = 2

    def __init__(self, message: str, code: int) -> None:
        self.message = message
        self.code = code


class FakeResponse:
    def __init__(self, output_tensors: list[FakeTensor] | None = None,
                 error: FakeError | None = None) -> None:
        self.output_tensors = output_tensors or []
        self.error = error


class TritonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = FakeEncoder()
        self.model = TritonPythonModel()
        self.model.encoder = self.encoder
        self.model.dimensions = 256
        self.model.max_batch_size = 8
        self.model.pb = cast(Any, SimpleNamespace(get_input_tensor_by_name=lambda request, name: request,
            Tensor=FakeTensor, InferenceResponse=FakeResponse, TritonError=FakeError))

    def test_combines_requests_and_restores_request_boundaries(self) -> None:
        """One encoder call covers several requests and preserves their row order."""
        responses = self.model.execute([FakeTensor('TEXT', [[b'first'], [b'second']]),
                                        FakeTensor('TEXT', [['third']])])
        self.assertEqual(self.encoder.calls, [['first', 'second', 'third']])
        self.assertEqual([r.output_tensors[0].values.shape for r in responses], [(2, 256), (1, 256)])
        self.assertEqual(responses[1].output_tensors[0].values[0, 2], 1)
        self.assertEqual(responses[0].output_tensors[0].values.dtype, np.float32)

    def test_invalid_requests_do_not_poison_valid_requests(self) -> None:
        """Bad UTF-8, empty text, wrong shape and overlength text fail separately."""
        for value in ([[b'\xff']], [[' ']], [['too long']], ['wrong shape']):
            with self.subTest(value=value):
                self.encoder.calls.clear()
                responses = self.model.execute([FakeTensor('TEXT', value), FakeTensor('TEXT', [['valid']])])
                self.assertEqual(responses[0].error.code, FakeError.INVALID_ARG)
                self.assertIsNone(responses[1].error)
                self.assertEqual(self.encoder.calls, [['valid']])
        self.model.execute([FakeTensor('TEXT', [[' ']])])
        self.assertEqual(len(self.encoder.calls), 1)

    def test_bad_model_output_fails_all_affected_requests(self) -> None:
        """No partial vectors escape when inference fails or returns invalid data."""
        for result in ({'vectors': [], 'prompt_tokens': 0},
                       {'vectors': [[float('nan')] * 256] * 2, 'prompt_tokens': 2}):
            with self.subTest(result=result), patch.object(self.encoder, 'encode', return_value=result), \
                 self.assertLogs('embeddingserver_triton.backend', level='ERROR'):
                responses = self.model.execute([FakeTensor('TEXT', [['one']]), FakeTensor('TEXT', [['two']])])
                self.assertTrue(all(r.error.code == FakeError.INTERNAL for r in responses))

    def test_repository_has_profile_batching_and_one_cpu_instance(self) -> None:
        """Rendered model metadata matches the same profile used by the encoder."""
        profile = load_settings().model
        config = model_configuration(profile, 8, 2000, 64)
        self.assertIn('max_batch_size: 8', config)
        self.assertIn('max_queue_size: 64', config)
        self.assertIn('count: 1 kind: KIND_CPU', config)
        self.assertIn(json.dumps(profile.model_dump_json()), config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_repository(root, profile, 8, 2000, 64)
            self.assertEqual((root / 'embedding/config.pbtxt').read_text(), config)
            self.assertIn('TritonPythonModel', (root / 'embedding/1/model.py').read_text())
        for maximum, delay, queue in ((0, 1, 1), (1, -1, 1), (1, 0, 0)):
            with self.assertRaises(ValueError):
                model_configuration(profile, maximum, delay, queue)

    def test_initialize_uses_scheduler_batch_size_and_checks_identity(self) -> None:
        """The model loads once and does not internally split scheduled batches."""
        profile = load_settings().model
        config = {'max_batch_size': 8, 'parameters': {
            'embedding_configuration': {'string_value': profile.model_dump_json()}}}
        settings = load_settings()
        with patch('embeddingserver_triton.backend.load_settings', return_value=settings), \
             patch.dict('sys.modules', {'triton_python_backend_utils': self.model.pb}), \
             patch('embeddingserver_triton.backend.SentenceEncoder', return_value=self.encoder) as factory:
            model = TritonPythonModel()
            model.initialize({'model_config': json.dumps(config)})
            self.assertEqual(factory.call_args.args[0].batch_size, 8)
            config['parameters']['embedding_configuration']['string_value'] = '{}'
            with self.assertRaisesRegex(ValueError, 'differs'):
                model.initialize({'model_config': json.dumps(config)})
            self.assertEqual(factory.call_count, 1)

    def test_gpu_configuration_and_instance_validation(self) -> None:
        """GPU placement belongs to runtime settings, not vector identity."""
        settings = load_settings().model_copy(update={'device': 'cuda'})
        config = model_configuration(settings.model, 4, 2000, 64, 'cuda')
        self.assertIn('kind: KIND_GPU gpus: [0]', config)
        self.assertIn(json.dumps(settings.model.model_dump_json()), config)
        arguments = {'model_config': json.dumps({'max_batch_size': 4, 'parameters': {
            'embedding_configuration': {'string_value': settings.model.model_dump_json()}}}),
            'model_instance_kind': 'GPU', 'model_instance_device_id': '0'}
        with patch('embeddingserver_triton.backend.load_settings', return_value=settings), \
             patch.dict('sys.modules', {'triton_python_backend_utils': self.model.pb}), \
             patch('embeddingserver_triton.backend.SentenceEncoder', return_value=self.encoder) as factory:
            self.model.initialize(arguments)
            self.assertEqual(factory.call_args.args[0].device, 'cuda')
            self.assertEqual(factory.call_args.args[0].batch_size, 4)
            arguments['model_instance_kind'] = 'CPU'
            with self.assertRaisesRegex(ValueError, 'instance kind'):
                self.model.initialize(arguments)
            self.assertEqual(factory.call_count, 1)


if __name__ == '__main__':
    unittest.main()
