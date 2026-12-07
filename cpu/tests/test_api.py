"""Verify the HTTP contract with a deterministic model and no inference dependencies."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import math
import struct
from threading import Event
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from embeddingserver_cpu.api import create_app
from embeddingserver.engine import EncodedBatch, InputTooLong
from embeddingserver.settings import Settings, load_settings


class FakeEncoder:
    """Return unit vectors and record the exact input passed by the caller."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> EncodedBatch:
        self.calls.append(texts)
        return {'vectors': [[1.0] + [0.0] * 255 for _ in texts],
                'prompt_tokens': sum(len(text.split()) for text in texts)}


class APITests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings()
        self.model = self.settings.model.model_id
        self.encoder = FakeEncoder()
        self.factory = Mock(return_value=self.encoder)
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        self.client = self.resources.enter_context(TestClient(create_app(self.settings, self.factory)))

    def test_batch_single_input_and_model_loaded_once(self) -> None:
        """Preserve caller formatting, response order, usage and one shared model."""
        inputs = ['title: none | text: La France libre', 'task: search result | query: de Gaulle']
        response = self.client.post('/v1/embeddings', json={'model': self.model, 'input': inputs,
            'dimensions': 256, 'encoding_format': 'float', 'user': 'test'})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['object'], 'list')
        self.assertEqual(payload['model'], self.model)
        self.assertEqual([item['index'] for item in payload['data']], [0, 1])
        self.assertEqual(payload['usage']['total_tokens'], sum(len(text.split()) for text in inputs))
        self.assertEqual(payload['usage']['prompt_tokens'], payload['usage']['total_tokens'])
        for item in payload['data']:
            self.assertEqual(item['object'], 'embedding')
            self.assertEqual(len(item['embedding']), 256)
            self.assertAlmostEqual(sum(value * value for value in item['embedding']), 1)
        self.assertEqual(self.client.post('/v1/embeddings', json={'model': self.model, 'input': 'again'}).status_code, 200)
        self.assertEqual(self.encoder.calls, [inputs, ['again']])
        self.factory.assert_called_once_with(self.settings)

    def test_base64_is_little_endian_float32(self) -> None:
        """Encode each vector as 256 little-endian IEEE FP32 coordinates."""
        response = self.client.post('/v1/embeddings', json={'model': self.model, 'input': 'hello', 'encoding_format': 'base64'})
        vector = response.json()['data'][0]['embedding']
        decoded = base64.b64decode(vector, validate=True)
        self.assertEqual(len(decoded), 256 * 4)
        self.assertEqual(struct.unpack('<256f', decoded), (1.0, *([0.0] * 255)))

    def test_ready_models_and_documented_contract(self) -> None:
        """Report immutable identity separately from the standard model list."""
        ready = self.client.get('/health/ready')
        self.assertEqual(ready.json(), {'status': 'ready', 'configuration': self.settings.model.model_dump()})
        models = self.client.get('/v1/models').json()
        self.assertEqual(models['object'], 'list')
        self.assertEqual(models['data'][0]['id'], self.model)
        schema = self.client.get('/openapi.json').json()
        self.assertIn('/v1/embeddings', schema['paths'])
        self.assertNotIn('/admin/shutdown', schema['paths'])
        self.assertEqual(self.client.post('/admin/shutdown').status_code, 404)

    def test_invalid_requests_use_openai_error_envelopes(self) -> None:
        """Reject unsupported and malformed input without invoking the model."""
        invalid: list[dict[str, object]] = [
            {'input': ''}, {'input': ['   ']}, {'input': []}, {'input': [1, 2]},
            {'input': [[1, 2]]}, {'input': True}, {'input': ['x'] * 129},
            {'dimensions': 0}, {'dimensions': True}, {'dimensions': 768},
            {'encoding_format': 'json'}, {'unknown': 'value'},
        ]
        for fields in invalid:
            with self.subTest(fields=fields):
                response = self.client.post('/v1/embeddings', json={'model': self.model, 'input': 'x', **fields})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()['error']['type'], 'invalid_request_error')
                self.assertEqual(set(response.json()['error']), {'message', 'type', 'param', 'code'})
        wrong_model = self.client.post('/v1/embeddings', json={'model': 'missing', 'input': 'x'})
        self.assertEqual(wrong_model.status_code, 404)
        self.assertEqual(wrong_model.json()['error']['code'], 'model_not_found')
        self.assertEqual(self.encoder.calls, [])

    def test_runtime_batch_limit(self) -> None:
        """Allow an operator to lower the documented maximum request size."""
        settings = Settings(model=self.settings.model, cache=self.settings.cache, max_inputs=1)
        with TestClient(create_app(settings, self.factory)) as client:
            response = client.post('/v1/embeddings', json={'model': self.model, 'input': ['a', 'b']})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.encoder.calls, [])

    def test_overlength_input_is_a_client_error(self) -> None:
        """A token limit failure is explicit and never silently truncates text."""
        class LongEncoder(FakeEncoder):
            def encode(self, texts: list[str]) -> EncodedBatch:
                raise InputTooLong('input[0] exceeds the limit')

        with TestClient(create_app(self.settings, lambda _: LongEncoder())) as client:
            response = client.post('/v1/embeddings', json={'model': self.model, 'input': 'too long'})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()['error']['code'], 'context_length_exceeded')

    def test_inference_and_invalid_output_are_server_errors(self) -> None:
        """Bad model output is a server failure, with no partial vector response."""
        for vector in ([], [0.0] * 256, [math.nan] * 256):
            encoder = Mock()
            encoder.encode.return_value = {'vectors': [vector], 'prompt_tokens': 1}
            with TestClient(create_app(self.settings, lambda _: encoder)) as client:
                with self.assertLogs('embeddingserver_cpu.api', level='ERROR'):
                    response = client.post('/v1/embeddings', json={'model': self.model, 'input': 'x'})
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.json()['error']['type'], 'server_error')
            self.assertNotIn('data', response.json())

    def test_inference_is_serial_and_readiness_does_not_wait(self) -> None:
        """Two callers share one inference lock while readiness stays responsive."""
        entered, release = Event(), Event()
        active = 0
        peak = 0

        class SlowEncoder(FakeEncoder):
            def encode(self, texts: list[str]) -> EncodedBatch:
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('Test timed out')
                result = super().encode(texts)
                active -= 1
                return result

        encoder = SlowEncoder()
        with TestClient(create_app(self.settings, lambda _: encoder)) as client, ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client.post, '/v1/embeddings', json={'model': self.model, 'input': 'first'})
            try:
                self.assertTrue(entered.wait(5))
                second = pool.submit(client.post, '/v1/embeddings', json={'model': self.model, 'input': 'second'})
                self.assertEqual(client.get('/health/ready').status_code, 200)
            finally:
                release.set()
            self.assertEqual(first.result(5).status_code, 200)
            self.assertEqual(second.result(5).status_code, 200)
        self.assertEqual(peak, 1)
        self.assertEqual(len(encoder.calls), 2)


if __name__ == '__main__':
    unittest.main()
