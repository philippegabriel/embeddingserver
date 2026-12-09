"""Check a published bucketed Inf2 endpoint against frozen FP32 CPU vectors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
from typing import TypedDict, cast
import urllib.error
import urllib.request

import numpy as np
from numpy.typing import NDArray


type Vectors = NDArray[np.float32]


class TextInput(TypedDict):
    name: str
    shape: list[int]
    datatype: str
    data: list[str]


class Request(TypedDict):
    inputs: list[TextInput]


class Parameter(TypedDict):
    string_value: str


class Configuration(TypedDict):
    max_batch_size: int
    parameters: dict[str, Parameter]


class Profile(TypedDict):
    max_tokens: int


class Reference(TypedDict):
    texts: list[str]
    vectors: list[list[float]]
    tokens: list[int]
    short_count: int
    overlength: str


class Output(TypedDict):
    name: str
    shape: list[int]
    datatype: str
    data: list[float]


class Response(TypedDict):
    outputs: list[Output]


class Measurement(TypedDict):
    scenario: str
    batch_size: int
    concurrency: int
    texts: int
    long_texts: int
    seconds: list[float]
    median_texts_per_second: float


class Result(TypedDict):
    status: str
    tokens: list[int]
    max_coordinate_difference: float
    min_cosine_similarity: float
    max_norm_error: float
    partial_batches: list[int]
    error_isolation: bool
    overlength_rejected: bool
    throughput: list[Measurement]


def infer(endpoint: str, texts: list[str]) -> Vectors:
    """Submit preformatted texts and check the returned FP32 matrix."""
    body: Request = {'inputs': [{'name': 'TEXT', 'shape': [len(texts), 1],
                       'datatype': 'BYTES', 'data': texts}]}
    request = urllib.request.Request(endpoint + '/v2/models/embedding/infer',
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as stream:
        response = cast(Response, json.load(stream))
    output = next(value for value in response['outputs'] if value['name'] == 'EMBEDDINGS')
    if output['shape'] != [len(texts), 256] or output['datatype'] != 'FP32':
        raise AssertionError('Unexpected response shape or dtype')
    return np.asarray(output['data'], dtype=np.float32).reshape(output['shape'])


def main() -> None:
    """Validate both shapes, then measure short, long and mixed concurrent requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--short-only', action='store_true',
        help='Use only the original short texts to compare the previous 384-token image')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    reference = cast(Reference, json.loads(arguments.reference.read_text()))
    expected = np.asarray(reference['vectors'], dtype=np.float32)
    differences: list[float] = []
    cosines: list[float] = []
    norms: list[float] = []

    def check(indices: list[int]) -> None:
        """Compare every returned vector in original order with its CPU reference."""
        actual = infer(arguments.endpoint, [reference['texts'][index] for index in indices])
        selected = expected[indices]
        difference = float(np.max(np.abs(actual - selected)))
        norm_error = float(np.max(np.abs(np.linalg.norm(actual, axis=1) - 1)))
        if not np.isfinite(actual).all() or difference > 1e-5 or norm_error > 1e-4:
            raise AssertionError(f'Vectors differ from CPU: difference={difference}, norm={norm_error}')
        differences.append(difference)
        norms.append(norm_error)
        cosines.append(float(np.min(np.sum(actual * selected, axis=1) / (
            np.linalg.norm(actual, axis=1) * np.linalg.norm(selected, axis=1)))))

    with urllib.request.urlopen(arguments.endpoint + '/v2/models/embedding/config') as stream:
        configuration = cast(Configuration, json.load(stream))
    profile = cast(Profile, json.loads(
        configuration['parameters']['embedding_configuration']['string_value']))
    maximum = 384 if arguments.short_only else 1024
    assert profile['max_tokens'] == maximum and configuration['max_batch_size'] == 4
    # Every boundary appears alone and in 2/3/4-row batches containing shorter inputs.
    checked_count = reference['short_count'] if arguments.short_only else len(expected)
    for index in range(checked_count):
        for size in (1, 2, 3, 4):
            check([0] * (size - 1) + [index])
    rejected = False
    try:
        infer(arguments.endpoint, [reference['overlength']])
    except urllib.error.HTTPError as error:
        rejected = error.code == 400 and str(maximum).encode() in error.read()
    if not rejected:
        raise AssertionError('1025-token input was not rejected as INVALID_ARG')

    def isolated(index: int) -> bool:
        """Concurrent invalid requests must not fail otherwise valid requests."""
        if index % 2:
            check([index % checked_count])
        else:
            try:
                infer(arguments.endpoint, [reference['overlength']])
            except urllib.error.HTTPError as error:
                return error.code == 400
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        if not all(pool.map(isolated, range(24))):
            raise AssertionError('Concurrent request-level error isolation failed')
    short = list(range(reference['short_count']))
    long = [index for index, count in enumerate(reference['tokens']) if count > 384]
    # Repeated frozen texts measure serving throughput, not new semantic coverage.
    scenarios = [('short', short * 200)]
    mixed = short * 200
    for position in range(0, len(mixed), 100):
        mixed[position] = long[(position // 100) % len(long)]
    if not arguments.short_only:
        scenarios.extend([('long', long * 40), ('mixed_1_percent_long', mixed)])
    measurements: list[Measurement] = []
    for name, indices in scenarios:
        batches = [indices[start:start + 4] for start in range(0, len(indices), 4)]
        durations: list[float] = []
        for _ in range(3):
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(check, batches))
            durations.append(time.monotonic() - started)
        measurements.append({'scenario': name, 'batch_size': 4, 'concurrency': 8,
            'texts': len(indices), 'long_texts': sum(reference['tokens'][i] > 384 for i in indices),
            'seconds': durations,
            'median_texts_per_second': len(indices) / statistics.median(durations)})
        print(json.dumps(measurements[-1]), flush=True)
    result: Result = {'status': 'passed', 'tokens': reference['tokens'][:checked_count],
        'max_coordinate_difference': max(differences), 'min_cosine_similarity': min(cosines),
        'max_norm_error': max(norms), 'partial_batches': [1, 2, 3, 4],
        'error_isolation': True, 'overlength_rejected': rejected, 'throughput': measurements}
    arguments.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
