# Triton embedding server

This alternative deployment uses NVIDIA Triton instead of FastAPI/Uvicorn. The
original HTTP prototype remains available through `cpu/compose.cpu.yaml`. Neither service
is connected to Airflow yet. Do not combine the two Compose files: this file
starts a separate Compose project.

The encoder remains SentenceTransformers, FP32, the same pinned model and
normalized 256-dimensional vectors. No ONNX export or TensorRT conversion is
involved. NVIDIA supplies the scheduler, dynamic batching, HTTP/gRPC transport,
model readiness and metrics. Startup prepares the pinned revision with the Hugging Face CLI when needed, then
loads weights once from the writable persistent Hugging Face cache.

An experimental compiled Inferentia 2 variant is documented separately in
[the Inf2 guide](README.inf2.md). It bundles a fixed-shape TorchScript model and
uses NeuronX instead of SentenceTransformers at serving time. The CPU and Quadro
variants described here retain their existing behavior.

## Run locally

Create the cache and configure optional authentication as described in the
[root README](../README.md). From the repository root:

```bash
docker compose -f triton/compose.triton.cpu.yaml pull
docker compose -f triton/compose.triton.cpu.yaml up -d --wait --wait-timeout 1800
curl http://127.0.0.1:8092/v2/health/ready
curl http://127.0.0.1:8092/v2/models/embedding/config
```

The build extracts Triton 26.10's server and Python backend from the pinned
NVIDIA image into a small Ubuntu 24.04 runtime. It copies only the CUDA runtime
and DCGM libraries linked by Triton; it does not include the CUDA toolkit or
other backends. Inference uses CPU-only PyTorch and requires no GPU. Dependencies
come from `uv.lock`; the Python backend and application share Python 3.12.
The resulting image is about **1.35 GB**; see [image-size validation](image-size.md).

Both Triton Dockerfiles use BuildKit cache mounts for uv downloads. Use the
explicit `docker compose -f ... build` commands for development (or Docker with
BuildKit/buildx enabled). Deployment pulls prebuilt images; see the
[deployment guide](../DEPLOYMENT.md). Only
`pyproject.toml` and `uv.lock` precede the dependency installation layer, so
editing documentation or application sources does not repeat dependency downloads.
Cache mounts remain on the build host and are not copied into the runtime image.
Application packages also occupy a separate layer, so code-only updates can reuse
the large installed dependency layer.

The usual `EMBEDDING_CONFIG`, `EMBEDDING_HF_HUB_CACHE`, `EMBEDDING_THREADS`,
`EMBEDDING_UID`, `EMBEDDING_GID` and `EMBEDDING_MEMORY` settings apply. The model
repository is generated under `/tmp/embeddingserver-models` at startup; it contains
only model configuration and an adapter import, never input texts or embeddings.

## GPU deployment

The GPU variant uses the same protocol, queue, model revision, FP32 computation
and normalized 256-dimensional vectors. Device selection is a runtime setting,
not part of vector identity. There is one model instance on CUDA device 0. CUDA
startup failures stop the service; there is no automatic CPU fallback.

Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the Docker host and configure its Docker runtime first. The graphics driver
must already work (`nvidia-smi`). From the repository root:

```bash
docker compose -f triton/compose.triton.cpu.yaml -f triton/compose.triton.quadroM2000M.yaml pull
docker compose -f triton/compose.triton.cpu.yaml -f triton/compose.triton.quadroM2000M.yaml up -d --wait --wait-timeout 1800
curl http://127.0.0.1:8092/v2/health/ready
# Run the usual async check from the separate client/test environment.
uv run --locked --group triton-client python -m embeddingserver_triton.check
docker compose -f triton/compose.triton.cpu.yaml -f triton/compose.triton.quadroM2000M.yaml down
```

Stop the CPU Triton deployment before switching: these variants share the Compose
service name and ports. `compose.triton.quadroM2000M.yaml` is an override, not a standalone file.
It reserves GPU 0 and sets `EMBEDDING_DEVICE=cuda`. The GPU default maximum batch
size is 4, unless `TRITON_MAX_BATCH_SIZE` is explicitly set (including in `.env`).
Long padded batches can exceed GPU memory; lower this setting if inference runs
out of memory. No partial results are returned and no automatic retries occur.

This deployment deliberately targets the P50's legacy Maxwell GPU. The build
copies only Triton 24.12's server and Python backend into NVIDIA's CUDA 12.6.3
runtime-only base. PyTorch supplies the complete locked CUDA inference libraries;
no framework packages are manually removed. The result is about **7.32 GB**,
down from 20.26 GB. The pinned Python backend requires NumPy 1.x; the separate
`model-gpu` dependency group locks compatible packages. PyTorch 2.14's CUDA 12.6
build retains Maxwell kernels. TF32 is disabled; weights and computation remain
FP32. The CPU deployment keeps Triton 26.10 and NumPy 2.x.

NVIDIA's Triton 24.12 supported GPU floor is compute capability 6.0. The P50 is
5.0, so the override explicitly lowers Triton's admission threshold to 5.0 and
uses PyTorch for the inference kernels. GPU telemetry is disabled in this override
because the P50 lacks power/energy counters; request statistics and CPU metrics
remain enabled. The compact runtimes include the DCGM core library linked by
Triton, but omit its GPU diagnostic modules and large CUDA proxy libraries.
Enabling full DCGM GPU telemetry would require adding those matching components;
host-side `nvidia-smi` remains available. This is experimental legacy hardware
support, not a claim of NVIDIA certification. Lowering this threshold does not
make an incompatible PyTorch/CUDA build work. See the [P50 GPU validation report](validation-p50-gpu.md)
for what was actually tested. Modern GPU support and tuning should be checked
separately rather than assuming the P50 settings are optimal.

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
100% GPU utilisation. Length-aware optimisation and GPU tuning require
measurements on representative data. The default image retains CPU-only PyTorch;
the GPU override below installs the CUDA build.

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
docker compose -f triton/compose.triton.cpu.yaml logs triton
docker compose -f triton/compose.triton.cpu.yaml down
```

Ports bind to loopback and no authentication is configured. Remote deployment
requires an appropriate private network or authenticated transport.

## Development

The adapter tests use a fake Triton interface and fake encoder; they require no
NVIDIA runtime, weights, PyTorch or GPU:

```bash
uv run --locked --group test pyright
uv run --locked --group test python -m unittest discover -s triton/tests
docker compose -f triton/compose.triton.cpu.yaml config --quiet
```

GPU compatibility references: [Triton 24.12 release notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-24-12.html),
[PyTorch CUDA 12.6 support](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).

References: [Python backend](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/python_backend/README.html),
[dynamic batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html),
[client libraries](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/client/README.html).
