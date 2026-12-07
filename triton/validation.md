# Local CPU validation — 7 December 2026

Hardware: Intel Core i7-8650U laptop, four encoder threads, CPU-only PyTorch.
Triton 2.74.0 from NVIDIA 26.10, Python backend, one model instance, maximum
batch size 8, queue delay 2,000 microseconds, queue limit 64 requests.

The default pinned EmbeddingGemma2 profile was used: FP32, 256 dimensions,
normalized vectors. No weights were downloaded or modified during inference.

## Real container check

The container built and reached model-ready state. The validation client sent
three short French inputs (a transcript-style document, a titled description and
a query), repeated four times, with eight requests in flight. The reference
vectors came from the previous FastAPI CPU validation, already compared against
the RadioFrance batch encoder. All inputs were preformatted identically.

| Measurement | Result |
| --- | --- |
| Requests / vectors | 12 |
| Encoder executions (Triton counter delta) | 2 |
| Average texts per execution | 6 |
| Output type and dimensions | FP32, 256 |
| Maximum coordinate difference from reference | 1.257285475730896e-7 |
| Minimum cosine similarity to reference | 1.0 |
| Elapsed inference-request time | 0.425 seconds |

The short texts prove vector compatibility and request combining. Their timing
is **not** representative of transcript chunks and must not be used to forecast
GPU throughput or total pipeline duration. The model was already loaded.

Additional live checks passed: a blank input returned INVALID_ARGUMENT while a
concurrent valid request succeeded; a two-text request returned shape [2, 256];
a nine-text request was rejected by the configured maximum batch size of eight.
Model identity, finite coordinates and unit normalization were checked by the
client. Responses were binary gRPC tensors.

## Development checks

Pyright: zero errors or warnings. All 16 unit tests passed, including the original
HTTP tests and new Triton adapter tests. Both Compose definitions validated and
`uv lock --check` passed. The temporary test container was stopped after testing.

## Limits

GPU operation, GPU-optimal batching and Quadro M2000M compatibility remain
unverified. Airflow integration is unchanged. This prototype uses the full NVIDIA
image: the built image reports about **18 GB** of logical image size (shared layers
mean this is not necessarily additional disk usage for each rebuild). A smaller
runtime image is a possible later optimisation. CUDA warnings about unavailable
GPU memory pools/metrics are expected in this CPU-only deployment; the model
nevertheless loaded and inference succeeded.
