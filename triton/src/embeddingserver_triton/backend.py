"""Triton Python backend: combine scheduled requests into one encoder call."""

import importlib
import json
import logging
from typing import Any, Protocol, TypedDict

import numpy as np

from embeddingserver.engine import EncodedBatch, SentenceEncoder
from embeddingserver.settings import load_settings


class BatchEncoder(Protocol):
    def validate_inputs(self, texts: list[str]) -> list[int]:
        """Reject overlength inputs before admitting a request to inference."""
        ...

    def encode(self, texts: list[str]) -> EncodedBatch:
        """Encode a combined batch without changing text formatting."""
        ...


class AcceptedRequest(TypedDict):
    index: int
    start: int
    count: int


class TritonPythonModel:
    """Keep one encoder loaded and return one response per original request."""

    def initialize(self, args: dict[str, str]) -> None:
        """Read Triton's model configuration and load the pinned encoder."""
        self.pb = importlib.import_module('triton_python_backend_utils')
        config = json.loads(args['model_config'])
        settings = load_settings()
        advertised = json.loads(config['parameters']['embedding_configuration']['string_value'])
        if advertised != settings.model.model_dump():
            raise ValueError('Triton model configuration differs from encoder configuration')
        expected_kind = 'GPU' if settings.device == 'cuda' else 'CPU'
        if args.get('model_instance_kind', expected_kind) != expected_kind:
            raise ValueError('Triton instance kind differs from the configured encoder device')
        if settings.device == 'cuda' and args.get('model_instance_device_id', '0') != '0':
            raise ValueError('Only CUDA device 0 is supported')
        self.max_batch_size = int(config['max_batch_size'])
        self.dimensions = settings.model.dimensions
        # Triton already limits the total rows in execute(); do not split them again.
        settings = settings.model_copy(update={'batch_size': self.max_batch_size})
        self.encoder: BatchEncoder = SentenceEncoder(settings)
        logging.getLogger(__name__).info('Triton encoder ready; maximum batch size %s', self.max_batch_size)

    def execute(self, requests: list[Any]) -> list[Any]:
        """Validate requests separately, combine valid texts, then split results."""
        responses: list[Any] = [None] * len(requests)
        accepted: list[AcceptedRequest] = []
        texts: list[str] = []
        for index, request in enumerate(requests):
            try:
                tensor = self.pb.get_input_tensor_by_name(request, 'TEXT')
                if tensor is None:
                    raise ValueError('TEXT is required')
                values = tensor.as_numpy()
                if values.ndim != 2 or values.shape[1] != 1 or not 1 <= values.shape[0] <= self.max_batch_size:
                    raise ValueError(f'TEXT must have shape [N, 1], with 1 <= N <= {self.max_batch_size}')
                decoded = [value.decode('utf-8') if isinstance(value, bytes) else value
                           for value in values[:, 0].tolist()]
                if any(not isinstance(value, str) or not value.strip() for value in decoded):
                    raise ValueError('TEXT must contain nonempty UTF-8 strings')
                self.encoder.validate_inputs(decoded)
                accepted.append({'index': index, 'start': len(texts), 'count': len(decoded)})
                texts.extend(decoded)
            except (ValueError, UnicodeError) as exc:
                responses[index] = self.pb.InferenceResponse(error=self.pb.TritonError(
                    str(exc), self.pb.TritonError.INVALID_ARG))
        if not accepted:
            return responses
        try:
            if len(texts) > self.max_batch_size:
                raise RuntimeError('Scheduler exceeded the configured maximum batch size')
            result = self.encoder.encode(texts)
            vectors = np.asarray(result['vectors'], dtype=np.float32)
            if (vectors.shape != (len(texts), self.dimensions) or
                    not np.isfinite(vectors).all() or
                    not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=0.0001, rtol=0)):
                raise RuntimeError('Encoder returned invalid normalized vectors')
            for item in accepted:
                output = vectors[item['start']:item['start'] + item['count']].copy()
                responses[item['index']] = self.pb.InferenceResponse(
                    output_tensors=[self.pb.Tensor('EMBEDDINGS', output)])
        except Exception:
            logging.getLogger(__name__).exception('Triton embedding inference failed')
            for item in accepted:
                responses[item['index']] = self.pb.InferenceResponse(
                    error=self.pb.TritonError('Embedding inference failed', self.pb.TritonError.INTERNAL))
        return responses
