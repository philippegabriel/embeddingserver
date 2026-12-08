# Embedding server

Two standalone serving implementations share one pinned SentenceTransformers
encoder and model configuration. Neither depends on RadioFrance, Airflow or a
database. Inputs are already formatted; the servers do not add prompts.

| Implementation | Interface | Scheduling | Guide |
| --- | --- | --- | --- |
| `cpu/` | FastAPI/Uvicorn, OpenAI-compatible HTTP | One inference call at a time | [CPU server](cpu/README.md) |
| `triton/` | NVIDIA Triton HTTP/gRPC inference protocol | Queued requests and dynamic batching | [Triton server](triton/README.md) |

Both implementations use FP32 inference and normalized
256-dimensional output from `google/embeddinggemma-2`, pinned to revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`. Triton defaults to CPU; its
[GPU deployment](triton/README.md#gpu-deployment) selects CUDA explicitly.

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

Both containers check the configured model and pinned revision before starting.
A complete cache is reused without network access. Missing or incomplete files
are downloaded with the Hugging Face CLI; inference then loads the local snapshot.
A failed download aborts startup. Weights and tokens are never part of an image.

Create a writable persistent cache before starting Compose:

```bash
mkdir -p "${HOME}/.cache/huggingface/hub"
```

The default cache is `~/.cache/huggingface/hub`. Set `EMBEDDING_HF_HUB_CACHE` to
another absolute host path if needed, and set `EMBEDDING_UID`/`EMBEDDING_GID` to
its owner's numeric IDs. Export `HF_TOKEN` when model access requires authentication;
never put it in a committed file. An optional `hf download` on the host can still
prepopulate the cache. The model revision comes from `config/model.json`, or the
absolute host file selected by `EMBEDDING_CONFIG`.

Run all commands from the repository root. See [image publishing and deployment](DEPLOYMENT.md)
for manual builds, pinned tags, private registry access and EC2 secret retrieval.

## Start one implementation

```bash
# Original HTTP server, loopback port 8090
docker compose -f cpu/compose.cpu.yaml pull
docker compose -f cpu/compose.cpu.yaml up -d --wait --wait-timeout 1800

# Or Triton: HTTP 8092, gRPC 8093, metrics 8094
docker compose -f triton/compose.triton.cpu.yaml pull
docker compose -f triton/compose.triton.cpu.yaml up -d --wait --wait-timeout 1800
```

Use the corresponding `docker compose -f ... stop` or `down` command to stop it.
The deployments are separate Compose projects. The compact Triton images are about **1.35 GB for CPU** and **7.32 GB for GPU**;
see the [image-size validation](triton/image-size.md).

## Development

Dependency groups separate serving and inference requirements:

- `test`: Pyright, NumPy, HTTP test client and CPU HTTP dependencies; no weights or PyTorch.
- `cpu`: FastAPI and Uvicorn for the original server.
- `model`: locked CPU inference dependencies for either server.
- `model-gpu`: CUDA 12.6 inference dependencies, Python 3.12 and NumPy 1.26
  for the legacy Triton GPU runtime. This group conflicts with `model`, `test`
  and `triton-client`; run tests and clients in the separate CPU environment.
- `triton-client`: NVIDIA's gRPC client and NumPy, without model weights.

```bash
uv sync --locked --group test
uv lock --check
uv run --locked --group test pyright
uv run --locked --group test python -m unittest discover -s tests
uv run --locked --group test python -m unittest discover -s cpu/tests
uv run --locked --group test python -m unittest discover -s triton/tests
docker compose -f cpu/compose.cpu.yaml config --quiet
docker compose -f triton/compose.triton.cpu.yaml config --quiet
docker compose -f triton/compose.triton.cpu.yaml -f triton/compose.triton.quadroM2000M.yaml config --quiet
```

Tests inject fake encoders and a fake Triton interface; no NVIDIA runtime, GPU or
model downloads are required. Real container validation is documented separately
in each guide. CI runs these same checks on pushes and pull requests.
