# Triton CPU prototype

This alternative deployment uses NVIDIA Triton instead of FastAPI/Uvicorn. The
original HTTP prototype remains available through `cpu/compose.yaml`. Neither service
is connected to Airflow yet. Do not combine the two Compose files: this file
starts a separate Compose project.

The encoder remains SentenceTransformers, CPU FP32, the same pinned model and
normalized 256-dimensional vectors. No ONNX export or TensorRT conversion is
involved. NVIDIA supplies the scheduler, dynamic batching, HTTP/gRPC transport,
model readiness and metrics. Model weights are loaded once, offline, from the
read-only Hugging Face cache.

## Run locally

Download the pinned model as described in the root README. From the repository
root:

```bash
docker compose -f triton/compose.yaml build
docker compose -f triton/compose.yaml up -d --wait --wait-timeout 180
curl http://127.0.0.1:8092/v2/health/ready
curl http://127.0.0.1:8092/v2/models/embedding/config
```

This uses the official NVIDIA 26.10 image, pinned by Linux x86-64 image digest.
It is substantially larger than the FastAPI image because it includes other
inference backends and CUDA libraries. This prototype uses only its Python
backend and does not require a GPU. Dependencies come from `uv.lock`; the Python
backend and application share the Python 3.12 package environment.

The usual `EMBEDDING_CONFIG`, `EMBEDDING_HF_HUB_CACHE`, `EMBEDDING_THREADS`,
`EMBEDDING_UID`, `EMBEDDING_GID` and `EMBEDDING_MEMORY` settings apply. The model
repository is generated under `/tmp/embeddingserver-models` at startup; it contains
only model configuration and an adapter import, never input texts or embeddings.

## Request contract

Use NVIDIA's inference protocol, not `/v1/embeddings`:

- Model name: `embedding`; version: `1`.
- Input: `TEXT`, type `BYTES` in the client / `TYPE_STRING` in model configuration,
  shape `[N, 1]`, containing already formatted UTF-8 texts.
- Output: `EMBEDDINGS`, type `FP32`, shape `[N, dimensions]`. The order matches the
  input order. The gRPC client transfers tensors in binary.
- Model configuration parameters include `embedding_configuration`, a JSON string
  containing the exact immutable model identity. Clients must check it before
  submitting work. Triton's model name/version alone does not identify the Hub
  checkpoint revision.
- Empty, malformed UTF-8 and overlength texts fail their request before inference.
  Other valid requests scheduled alongside them can still complete. Inference
  errors fail all affected requests without publishing partial vectors.

## Producer and consumer

The async client keeps a bounded number of requests in flight. Triton queues the
requests, dynamically forms batches, and invokes the adapter with the selected
requests. The adapter combines their texts into **one encoder call** and splits
its output into the original responses. SentenceTransformers' internal batch size
matches Triton's maximum, so the combined batch is not split into single texts.

| Setting | Default | Meaning |
| --- | --- | --- |
| `TRITON_MAX_BATCH_SIZE` | 8 | Maximum combined texts in one scheduled batch; also the maximum texts per request |
| `TRITON_QUEUE_DELAY_US` | 2000 | Maximum scheduling delay used to form a batch |
| `TRITON_QUEUE_SIZE` | 64 | Maximum queued requests; excess work can be rejected |
| `TRITON_HTTP_PORT` | 8092 | Loopback HTTP health, configuration and inference |
| `TRITON_GRPC_PORT` | 8093 | Loopback gRPC inference |
| `TRITON_METRICS_PORT` | 8094 | Loopback Prometheus metrics |

`EMBEDDING_BATCH_SIZE` and `EMBEDDING_MAX_INPUTS` configure only the original HTTP
server; they do not override Triton scheduling. The CPU defaults are conservative,
not measured GPU-optimal settings. There is one model instance and one model copy.

This is **row-count batching**, not token-budget scheduling. Text lengths affect
memory use, padding and throughput. Maximum batch size, queue delay and client
concurrency still require benchmarking on representative inputs and target
hardware. Triton does not automatically select the fastest settings or guarantee
100% GPU utilisation. A GPU deployment, compatible CUDA/PyTorch packages and
length-aware optimisation are later work; the current image deliberately retains
CPU-only PyTorch. In particular, this does not establish Quadro M2000M support.

The queue and outstanding results are not durable jobs. Responses arrive through
the original concurrent calls; no polling API or separate result store is needed.
If the connection or server fails, the client fails its task and the operator
restarts the pipeline. Database transactions remain the client's responsibility.
Use bounded concurrency so a fast producer does not exhaust server memory.

## Validate concurrency and vectors

```bash
uv sync --locked --group test --group triton-client
uv run --locked --group triton-client python -m embeddingserver_triton.check
```

The check verifies model identity, output shape, FP32 dtype and normalization. It
submits 12 short texts with eight requests in flight and reports Triton model
execution counts before/after, demonstrating whether requests were combined.
`average_texts_per_execution` greater than one is direct evidence of batching.
Run it without other clients, since the counters are model-wide. This short CPU
smoke test is not a representative GPU throughput benchmark.

Optional arguments are `--url HOST:PORT`, `--concurrency N`, `--repeats N`,
`--output report.json` and `--reference reference.json`. The reference file has
`texts: list[str]` and matching `vectors: list[list[float]]` from the existing
encoder. With a reference, the check additionally requires maximum coordinate
difference <= 1e-5 and minimum cosine similarity >= 0.99999. Different batching
can introduce small floating-point differences.

```bash
curl http://127.0.0.1:8092/v2/models/embedding/stats
curl http://127.0.0.1:8094/metrics
docker compose -f triton/compose.yaml logs triton
docker compose -f triton/compose.yaml down
```

Ports bind to loopback and no authentication is configured. Remote deployment
requires an appropriate private network or authenticated transport.

## Development

The adapter tests use a fake Triton interface and fake encoder; they require no
NVIDIA runtime, weights, PyTorch or GPU:

```bash
uv run --locked --group test pyright
uv run --locked --group test python -m unittest discover -s triton/tests
docker compose -f triton/compose.yaml config --quiet
```

References: [Python backend](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/python_backend/README.html),
[dynamic batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html),
[client libraries](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/client/README.html).
