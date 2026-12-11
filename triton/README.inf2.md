# Experimental Triton / Inferentia 2 image

This variant follows NVIDIA's documented Python-backend integration: load a
compiled TorchScript `.pt` with `torch.jit.load`, register Neuron operators with
`torch-neuronx`, and execute through the Neuron runtime. It preserves our Triton
protocol: `TEXT` BYTES `[N, 1]` in; normalized FP32 `EMBEDDINGS` `[N, 256]` out.
It adds no query/document prefixes.

Reference: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/python_backend/inferentia/README.html#pytorch-neuronx-and-tensorflow-neuronx

## Current experimental limits

- Pinned EmbeddingGemma 2 revision `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- FP32 computation and 256 normalized output dimensions.
- Compiled tensor shape: batch 4, sequence length 512. Special tokens count
  towards that limit. Longer inputs are rejected, never silently truncated.
- Requests containing 1–4 texts are supported. The adapter pads sequences with
  the pinned pad token and pads incomplete batches by duplicating a valid row;
  it discards duplicate outputs before splitting responses by request.
- Triton combines concurrent requests up to four texts. Two KIND_CPU Python
  instances each load the same compiled model: `embedding_0` reserves Neuron
  core 0 and `embedding_1` reserves core 1. KIND_CPU describes the adapter
  process, not where model computation executes. Triton schedules queued batches
  across both workers; clients must send concurrent requests to keep them busy.
- This is not a replacement for the CPU/Quadro images' 8192-token contract.
  Do not point the production pipeline at this image before input routing and
  longer shapes are implemented and validated.

## Build on a CPU host

The compiled model is bundled in the image. Compilation is a separate step;
startup neither compiles nor downloads model weights. The current compiler
experiment and packaging procedure are documented in
`triton/validation-inf2-p50-packaging.md` and `triton/experiments/inf2/`.

Prepare this ignored build-artifact directory:

```text
triton/artifacts/inf2/
  model.pt                  # compiled TorchScript, not raw .neff
  compilation-result.json   # metadata emitted by the compilation probe
  profile.json              # the pinned model profile, max_tokens set to 512
  tokenizer/
    tokenizer.json
    tokenizer_config.json
```

The package must come from the matching validated compilation. The adapter
checks revision, FP32, dimensions and compiled shape against the profile.
The compiled executable includes weights and graph operations; no original
safetensors files are needed at startup.

From the repository root:

```sh
docker build -f triton/Dockerfile.triton.inf2 \
  -t embeddingserver:triton.inf2-experiment .
```

The root uv lock has a separate `model-inf2` group. SentenceTransformers and
Transformers are excluded. The pinned NeuronX dependencies currently pull in
`neuronx-cc` and NKI; these are retained to keep the supported dependency chain
intact. The pinned setuptools supplies the distutils compatibility still required
by NeuronX on Python 3.12; the Neuron console helpers are included in the runtime
environment. Their presence does not mean compilation runs during serving. Removing
that coupling would be a separate experiment.

The image reuses the pinned public Quadro image only as a donor for the extracted
NVIDIA Triton 24.12 server, Python backend and small linked libraries. Its CUDA
PyTorch stack, encoder and model-loading dependencies are not copied. The server
is not rebuilt. Tiny CUDA/DCGM libraries remain because those NVIDIA binaries
link them even when inference executes on Neuron. A future common Triton base
image could remove the naming dependency on the Quadro variant.

## Manual GitHub build and publication

Run **Build Triton Inf2 image** from GitHub Actions, or:

```sh
gh workflow run build-inf2.yml --ref main
```

Set the repository Actions secret `HF_TOKEN` to a Hugging Face token with access
to the pinned model. Only the download step receives it. The offline compiler
and serving image never receive the token. Compilation runs on a CPU runner;
no AWS resources are provisioned by this workflow.

The workflow checks source, downloads the pinned model with `hf`, cross-compiles
and checks tokenizer/CPU reference agreement, builds the serving image, checks
its bundled configuration, then publishes `triton.inf2-<commit>` to GHCR.
Builds from `main` also publish `triton-maxtoken512`. The image contains the model
and tokenizer; deployment needs neither a Hugging Face token nor compilation.
Compilation evidence is retained as a workflow artifact for 14 days.

These checks cannot verify accelerator execution. A separate, manually initiated
Inf2 test is required for numerical validation and throughput measurements.

## Run on Inf2

The host needs an AWS-supported Neuron kernel driver compatible with the bundled
userspace runtime (2.33.10). A matching Neuron Deep Learning AMI is suitable.
It does not need the model, Python libraries or compiler installed on the host.
This image cannot perform inference on the P50 or T480s.

```sh
docker compose -f triton/compose.triton.inf2.yaml pull
docker compose -f triton/compose.triton.inf2.yaml up -d --wait
docker compose -f triton/compose.triton.inf2.yaml logs -f triton
docker compose -f triton/compose.triton.inf2.yaml down
```

The Compose file maps `/dev/neuron0`, exposes both cores, and exposes HTTP/gRPC/metrics
on loopback ports 8092/8093/8094. Use an SSH tunnel when accessing a remote host.
No model cache or Hugging Face token is required. Readiness is strict: a model
load failure makes startup fail rather than advertising a ready embedding model.
The published model metadata advertises `max_tokens: 512`.

## Validation

```sh
uv run --locked --group test pyright
uv run --locked --group test python -m unittest discover -s tests
uv run --locked --group test python -m unittest discover -s cpu/tests
uv run --locked --group test python -m unittest discover -s triton/tests
```

Adapter tests use fakes to check partial batches, masks, row order, overlength
rejection and incompatible artifacts. They do not validate accelerator execution.
Numerical agreement, actual Triton requests and throughput require an Inf2 test.

The London Inf2 Spot test passed numerical agreement, partial batches and
overlength rejection, reaching 81–85 real chunks/s on one Neuron core. See
[the measured validation report](validation-inf2-serving.md) for methodology and limits.

The published image defaults to two workers. A subsequent London Spot test
validated both physical cores and measured 139.3 real chunks/s in sustained
four-text-request passes, versus 85.1 with one worker using the same image. See
[the published-image validation report](validation-inf2-published.md) for the
controlled comparison, workload limits and complete results.

## 512-token branch build

The `maxtoken-512` branch compiles one model with shape batch 4 × 512 tokens,
including special tokens, and keeps two NeuronCore workers. Run the manual
`Build Triton Inf2 image` workflow on this branch to publish
`ghcr.io/philippegabriel/embeddingserver:triton-maxtoken512` alongside its
commit-specific tag. The stable main-branch image tag is unchanged.
The compilation and packaging checks run on CPU; accelerator correctness and
throughput require a separate Inf2 test. Historical 384-token reports remain
records of their original measurements.
