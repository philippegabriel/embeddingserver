# Embedding server

Two standalone serving implementations share one pinned SentenceTransformers
encoder and model configuration. Neither depends on RadioFrance, Airflow or a
database. Inputs are already formatted; the servers do not add prompts.

| Implementation | Interface | Scheduling | Guide |
| --- | --- | --- | --- |
| `cpu/` | FastAPI/Uvicorn, OpenAI-compatible HTTP | One inference call at a time | [CPU server](cpu/README.md) |
| `triton/` | NVIDIA Triton HTTP/gRPC inference protocol | Queued requests and dynamic batching | [Triton server](triton/README.md) |

Both implementations currently use CPU FP32 inference and normalized
256-dimensional output from `google/embeddinggemma-2`, pinned to revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`. Triton GPU deployment and tuning are
future work; `cpu/` names the original implementation, not a distinction implying
that Triton currently uses a GPU.

## Layout

```text
cpu/                         FastAPI code, Dockerfile, Compose, tests and guide
triton/                      Triton adapter/client, deployment, tests and guide
src/embeddingserver/         Shared encoder, settings and config/model.json
tests/                       Shared encoder/configuration tests
pyproject.toml, uv.lock       One uv project and dependency lockfile
.env.example                 Optional settings for either deployment
```

Each implementation has its own `src/` package: `embeddingserver_cpu` and
`embeddingserver_triton`. Hatchling packages these alongside the shared
`embeddingserver` package. uv manages installation and the single lockfile.

## Prepare the model

Download weights once using the Hugging Face CLI, outside the containers:

```bash
hf download google/embeddinggemma-2 --revision 914f7f89142e33e77833254d9c9b90c3cef7303b
```

The default cache is `~/.cache/huggingface/hub`, mounted read-only. Missing weights
fail startup rather than triggering a download. Copy `.env.example` to `.env` if
settings need changing; `EMBEDDING_CONFIG` overrides should be absolute host paths.
Run all commands below and in both implementation guides from the repository root.
Docker build contexts remain the repository root.

## Start one implementation

```bash
# Original HTTP server, loopback port 8090
docker compose -f cpu/compose.yaml build
docker compose -f cpu/compose.yaml up -d --wait --wait-timeout 180

# Or Triton: HTTP 8092, gRPC 8093, metrics 8094
docker compose -f triton/compose.yaml build
docker compose -f triton/compose.yaml up -d --wait --wait-timeout 180
```

Use the corresponding `docker compose -f ... stop` or `down` command to stop it.
The deployments are separate Compose projects. The full NVIDIA-based Triton
image is about 18 GB; see its [validation report](triton/validation.md).

## Development

Dependency groups separate serving and inference requirements:

- `test`: Pyright, NumPy, HTTP test client and CPU HTTP dependencies; no weights or PyTorch.
- `cpu`: FastAPI and Uvicorn for the original server.
- `model`: locked CPU inference dependencies for either server.
- `triton-client`: NVIDIA's gRPC client and NumPy, without model weights.

```bash
uv sync --locked --group test
uv lock --check
uv run --locked --group test pyright
uv run --locked --group test python -m unittest discover -s tests
uv run --locked --group test python -m unittest discover -s cpu/tests
uv run --locked --group test python -m unittest discover -s triton/tests
docker compose -f cpu/compose.yaml config --quiet
docker compose -f triton/compose.yaml config --quiet
```

Tests inject fake encoders and a fake Triton interface; no NVIDIA runtime, GPU or
model downloads are required. Real container validation is documented separately
in each guide. CI runs these same checks on pushes and pull requests.
