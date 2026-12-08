# CPU HTTP server

Run commands from the repository root. The [Triton implementation](../triton/README.md)
is a separate alternative. Shared setup is in the [root README](../README.md).

A standalone CPU inference service built with uv, FastAPI and Uvicorn. It serves
an OpenAI-compatible embeddings API and keeps one SentenceTransformers model
loaded for the lifetime of the process. It has no dependency on RadioFrance,
Airflow or a database.

The default profile uses `google/embeddinggemma-2`, pinned revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`, FP32 computation and normalized
256-dimensional output. Inference runs on CPU. GPU deployment is a later step.

## Start the container

The root repository was initialized with `uv init`; dependencies are managed in
`pyproject.toml` and frozen in `uv.lock`. Model weights are kept outside the image.
At startup, the container uses the Hugging Face CLI to download the pinned revision
if the writable cache is incomplete. Complete cached models load without network
access. Create `~/.cache/huggingface/hub` first, and export `HF_TOKEN` if required.
See the [deployment guide](../DEPLOYMENT.md) for authentication and local builds.
Set `EMBEDDING_HF_HUB_CACHE` to another absolute host cache path when needed,
and set `EMBEDDING_UID`/`EMBEDDING_GID` to its owner's IDs.

```bash
mkdir -p "${HOME}/.cache/huggingface/hub"
docker compose -f cpu/compose.cpu.yaml pull
docker compose -f cpu/compose.cpu.yaml up -d --wait --wait-timeout 1800
curl http://127.0.0.1:8090/health/ready
```

The server is ready only after download and model loading finish. Download failures
stop startup; the server never substitutes another model revision. Published
images target Linux x86-64.

```bash
curl http://127.0.0.1:8090/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"google/embeddinggemma-2","input":["title: none | text: La France libre"],"dimensions":256,"encoding_format":"float"}'
```

Inputs are **already formatted text**. The service does not add a query prefix,
document prefix or default model prompt. This keeps formatting under the client's
control and avoids applying prompts twice.

## HTTP contract

The request and response envelopes follow the
[OpenAI embeddings API](https://developers.openai.com/api/reference/resources/embeddings/methods/create).
The supported subset is:

- `POST /v1/embeddings`: `model`, one string or 1–128 strings in `input`, optional
  `dimensions`, `encoding_format` (`float` or `base64`) and optional `user`.
- `dimensions` must match the configured server profile; omission uses that
  profile. Other dimensions receive HTTP 400 rather than changing the model.
- Output contains `object`, `data`, `model` and `usage`. Each vector has its
  original `index`. Token usage uses the actual model tokenizer, including its
  special tokens. Base64 encodes little-endian float32 coordinates.
- Token-array inputs are not supported. Empty texts and unknown request fields
  receive HTTP 400. Requests exceeding a model's token limit are rejected before
  inference; inputs are never silently truncated.
- Unknown model IDs return HTTP 404. Invalid model output or inference failures
  return HTTP 500. Errors use the OpenAI-style `error` envelope.
- `GET /v1/models` lists the single model served by this process. Its historical
  creation timestamp is unavailable, so `created` is 0.

`GET /health/ready` is a service-specific extension, separate from the OpenAI
contract. It reports `status` and the served `configuration`: model ID, revision,
precision, dimensions, normalization and token limit. A client can verify this
profile against its own frozen run configuration before submitting work.

Interactive documentation is at `/docs`; the generated OpenAPI document is at
`/openapi.json`.

## Configuration and deployment

The default model file is `src/embeddingserver/config/model.json`. Set
`EMBEDDING_CONFIG` to another JSON file (a host path for Compose). Configuration
is read once at startup; changing it requires recreating the server. Version 1
supports FP32, normalized output and one configured dimension count. Compatible
models must use a local SentenceTransformers snapshot and safetensors weights.

Runtime options do not change vector identity:

| Setting | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_BATCH_SIZE` | 1 | Internal inference batch size |
| `EMBEDDING_THREADS` | 4 | CPU inference threads |
| `EMBEDDING_MAX_INPUTS` | 128 | Maximum texts in one HTTP request, at most 128 |
| `EMBEDDING_PORT` | 8090 | Host port in Compose |
| `EMBEDDING_MEMORY` | 4g | Container memory limit |

One Uvicorn worker owns one model. Concurrent HTTP calls queue behind a single
inference lock; readiness remains responsive. Increasing the number of Uvicorn
workers would create additional model copies and is outside this deployment.

Compose binds to loopback and the service has no authentication. A remote
installation should use a private network or an authenticated proxy. The client
selects the server URL; no database connection or pipeline state reaches this
service. The Triton experiment uses NVIDIA's inference protocol; no OpenAI-compatible
interface is required for that deployment.

## Stop and failure behaviour

```bash
docker compose -f cpu/compose.cpu.yaml stop
docker compose -f cpu/compose.cpu.yaml down
```

Normal container/process shutdown releases the model. There is no HTTP shutdown
route, machine lifecycle manager or automatic restart policy. If inference or
its host fails, the caller fails its task and the operator restarts the pipeline.
Episode-level database commits and retry selection belong to the client.

## Development and checks

Keep API tests and type checking lightweight:

```bash
uv sync --locked --group test
uv run --locked --group test pyright
uv run --locked --group test python -m unittest discover -s cpu/tests
```

Tests inject a deterministic encoder and need no model weights or PyTorch. They
cover formatting, model reuse, request validation, float/base64 vectors, error
envelopes, token limits and serialized inference.

For native CPU inference, add the model dependency group:

```bash
uv sync --locked --group model --group cpu --group test
uv run --locked --group model --group cpu embeddingserver --host 127.0.0.1 --port 8090
```

`HF_HUB_CACHE`, `HF_HOME` and `XDG_CACHE_HOME` select the native cache. The Docker
image installs the locked model and cpu groups and uses the packaged virtual environment
directly at runtime; uv does not synchronize dependencies when requests arrive.
