"""Exercise concurrent gRPC inference and optionally compare reference vectors."""

import argparse
import asyncio
import importlib
import json
from pathlib import Path
import time
from typing import Any, TypedDict, cast

import numpy as np

from embeddingserver.settings import load_settings


class Reference(TypedDict):
    texts: list[str]
    vectors: list[list[float]]


class CheckReport(TypedDict):
    requests: int
    concurrency: int
    dimensions: int
    elapsed_seconds: float
    texts_per_second: float
    model_executions: int
    average_texts_per_execution: float
    max_coordinate_difference: float | None
    minimum_cosine_similarity: float | None


async def check(url: str, concurrency: int, repeats: int,
                reference: Reference | None = None) -> CheckReport:
    """Keep bounded requests in flight, check model identity and return metrics."""
    if concurrency < 1 or repeats < 1:
        raise ValueError('Concurrency and repeats must be positive')
    settings = load_settings()
    grpc = importlib.import_module('tritonclient.grpc')
    aio = importlib.import_module('tritonclient.grpc.aio')
    texts = reference['texts'] if reference else [
        'title: none | text: Le général de Gaulle pendant la guerre.',
        'title: La France libre | text: Une émission consacrée à la Résistance.',
        'task: search result | query: général de Gaulle pendant la guerre']
    if not texts:
        raise ValueError('At least one input is required')
    semaphore = asyncio.Semaphore(concurrency)
    async with aio.InferenceServerClient(url=url) as client:
        if not await client.is_model_ready('embedding'):
            raise RuntimeError('Triton embedding model is not ready')
        configuration = await client.get_model_config('embedding', as_json=True)
        advertised = json.loads(configuration['config']['parameters']['embedding_configuration']['string_value'])
        if advertised != settings.model.model_dump():
            raise ValueError('Server model identity differs from the local profile')
        before = await client.get_inference_statistics('embedding', as_json=True)

        async def submit(index: int, text: str) -> Any:
            """Return the vector for one request, leaving other requests in flight."""
            async with semaphore:
                tensor = grpc.InferInput('TEXT', [1, 1], 'BYTES')
                tensor.set_data_from_numpy(np.asarray([[text]], dtype=object))
                result = await client.infer('embedding', inputs=[tensor],
                    request_id=str(index), outputs=[grpc.InferRequestedOutput('EMBEDDINGS')])
                vector = result.as_numpy('EMBEDDINGS')
                if vector is None or vector.shape != (1, settings.model.dimensions):
                    raise RuntimeError('Unexpected embedding shape')
                if (vector.dtype != np.float32 or not np.isfinite(vector).all() or
                        not np.allclose(np.linalg.norm(vector, axis=1), 1.0, atol=0.0001, rtol=0)):
                    raise RuntimeError('Unexpected embedding dtype or normalization')
                return vector[0]

        inputs = texts * repeats
        started = time.perf_counter()
        vectors = np.stack(await asyncio.gather(*(submit(i, text) for i, text in enumerate(inputs))))
        elapsed = time.perf_counter() - started
        after = await client.get_inference_statistics('embedding', as_json=True)
    executions = (int(after['model_stats'][0].get('execution_count', '0')) -
                  int(before['model_stats'][0].get('execution_count', '0')))
    difference: float | None = None
    similarity: float | None = None
    if reference is not None:
        expected = np.asarray(reference['vectors'] * repeats, dtype=np.float32)
        if expected.shape != vectors.shape:
            raise ValueError('Reference vector shape differs from server output')
        difference = float(np.max(np.abs(vectors - expected)))
        similarity = float(np.min(np.sum(vectors * expected, axis=1) /
            (np.linalg.norm(vectors, axis=1) * np.linalg.norm(expected, axis=1))))
        if difference > 0.00001 or similarity < 0.99999:
            raise RuntimeError(f'Vector compatibility check failed: max difference {difference}, cosine {similarity}')
    return {'requests': len(inputs), 'concurrency': concurrency,
        'dimensions': settings.model.dimensions, 'elapsed_seconds': elapsed,
        'texts_per_second': len(inputs) / elapsed, 'model_executions': executions,
        'average_texts_per_execution': len(inputs) / executions if executions else 0,
        'max_coordinate_difference': difference, 'minimum_cosine_similarity': similarity}


def main() -> None:
    """Run the local smoke check; optionally compare a texts/vectors JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='127.0.0.1:8093', help='Triton gRPC host:port')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    reference = cast(Reference, json.loads(args.reference.read_text())) if args.reference else None
    report = asyncio.run(check(args.url, args.concurrency, args.repeats, reference))
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
