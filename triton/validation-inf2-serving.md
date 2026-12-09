# Triton / Inf2 serving validation — 9 December 2026

## Outcome

The compiled model ran successfully through Triton's Python backend on an
`inf2.xlarge` Spot instance in London. The runtime image does not contain
SentenceTransformers or Transformers. It uses standalone Tokenizers, PyTorch,
`torch-neuronx` and the Neuron runtime, following NVIDIA's documented integration:
https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/python_backend/inferentia/README.html#pytorch-neuronx-and-tensorflow-neuronx

The `.pt` was compiled on the P50, then bundled with its tokenizer and model
profile. Triton loaded it without downloading weights or compiling at startup.
Original safetensors files were not present in the serving bundle.

## Configuration

- Model `google/embeddinggemma-2`, revision
  `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- FP32, normalized 256-dimensional output.
- Fixed compiled shape: batch 4, sequence length 384.
- Triton 24.12 / server 2.53.0, Python backend, one KIND_CPU adapter instance.
- PyTorch 2.9.1+cpu, torch-neuronx 2.9.0.2.15.32035, compiler 2.26.6360.0.
- Neuron runtime 2.33.10, Neuron core 0 only. The other core was unused.
- Container: read-only root filesystem, writable temporary filesystem, 8 GiB
  memory limit and four-CPU limit. Only `/dev/neuron0` was mapped.
- Dynamic batching: maximum four texts, 2 ms queue delay, queue capacity 64.
- Public HTTP/gRPC transport was not exposed; endpoint ports bound to loopback.

## Accuracy and protocol

Twelve frozen representative transcript chunks contained 257–360 tokens.
Comparison against their saved CPU vectors found:

| Check | Result |
|---|---:|
| Maximum absolute coordinate difference | 4.172325134277344e-7 |
| Minimum cosine similarity | 1.0 at FP32 precision |
| Maximum deviation from unit norm | 4.76837158203125e-7 |
| Partial batch sizes | 1, 2, 3 and 4 passed |
| Overlength input | rejected with INVALID_ARG / HTTP 400 |

The adapter pads token sequences to 384, duplicates a valid row when fewer than
four texts are scheduled, and returns only the real rows. It never truncates
input. The existing backend preserves request boundaries and validates finite,
normalized vectors before returning them.

## Throughput

The client ran on the same EC2 instance over HTTP loopback, with eight concurrent
requests. Each pass processed 480 texts by repeating the twelve reference chunks;
there were three passes for each request batch size. These are repeated-data
throughput measurements, not additional independent accuracy samples.

| Texts per request | Pass durations (seconds) | Median real chunks/s |
|---:|---|---:|
| 1 | 5.921, 6.203, 5.796 | 81.07 |
| 4 | 5.641, 5.642, 5.643 | 85.07 |

Counts exclude internally duplicated padding rows. The timing includes HTTP,
tokenization, batching, inference and response handling; it excludes compilation,
image transfer and model startup. These are single-Neuron-core results and should
not be presented as the maximum throughput of the whole instance. Earlier direct
Neuron API and gRPC/GPU measurements use different serving paths; this is the
first validation of this compiled model through the new Triton image.

## Local build and checks

Built on the P50 as `embeddingserver:triton.inf2-experiment`, approximately
4.3 GB logical uncompressed size. Docker's containerd storage can report a larger
combined footprint for stored image content plus unpacked layers. The image was
streamed directly to EC2 through SSH, avoiding a large archive on the T480s.

- Project-root `uv run --locked --group test pyright`: passed.
- Explicit validation-client Pyright check: passed.
- Shared tests: 9 passed; CPU server tests: 8 passed; Triton tests: 9 passed.
- Compose configuration validation: passed.
- Build-time imports and absence of Transformers/SentenceTransformers: passed.
- P50 startup without a Neuron device: correctly failed model loading and strict
  readiness with the Neuron runtime's device-not-found error; no CPU fallback.

The locked NeuronX dependency chain currently includes `neuronx-cc` and NKI.
These were retained rather than bypassing dependencies. Python 3.12 compatibility
also requires the pinned setuptools distutils shim and Neuron's console helpers.
No compilation occurs during inference. This is a larger runtime dependency set
than a direct C-runtime implementation, which was deliberately not introduced.

## Lifecycle and scope

Instance `i-06d2e7c09c637e141`, Spot `inf2.xlarge`, `eu-west-2`, AMI
`ami-06fa582d7b4fb8180`. Launch recorded at 12:34:55 UTC; termination requested
at 12:50:53 UTC, then confirmed terminated. Automatic one-hour termination was
configured as a safeguard. The observed Spot quote was $0.1917/hour: approximately
$0.051 compute to the termination request, excluding shutdown time, EBS, IPv4 and
other charges; this is not an invoice. Most elapsed time was image transfer.

The instance, its root volume and temporary security group were removed. The
local temporary SSH private key was deleted after cleanup. No AWS credentials or private SSH keys were
copied to the P50 or EC2. The P50 image, compiled artifact and small evidence were
retained. No image was published and no commit or push was made.

Evidence: `triton/benchmarks/inf2-serving-20261209/`, including the serving result,
model configuration/statistics, image and server records. Source and deployment
instructions: `triton/README.inf2.md`. The compiled artifact remains on the P50 in
`triton/artifacts/inf2/`, ignored by Git.

This remains experimental: 384-token inputs only, one Neuron core, and no GitHub
image-build workflow yet. The existing CPU and Quadro variants were not changed.
Do not switch the production pipeline to this image before supporting and
validating its full input-length contract.

## Subsequent two-core configuration

After the single-core hardware measurement above, the Inf2 image was changed to
start two named Python workers, `embedding_0` and `embedding_1`. Each reserves
its own NeuronCore before loading the same compiled model. The image defaults to
cores 0–1; the compiled shape and model identity are unchanged.

The rebuilt image on the P50 is tagged
`embeddingserver:triton.inf2-two-core-experiment` and
`embeddingserver:triton.inf2-experiment`, image ID
`sha256:2c0e09472266e0d1aadfa7c727db4b4fb32d8f88c6bf16437cecb715da6e846b`.
Its logical uncompressed size is 4,326,148,804 bytes. The actual image launcher
was checked to generate two workers. Pyright passed on both checkouts; shared,
CPU and Triton tests passed (9 + 8 + 11), including per-worker core selection
before model loading. Compose validation passed. No new EC2 instance was started.
Two-core inference and throughput remain unverified on accelerator hardware;
the 81–85 chunks/s figures above still describe the earlier single-core image.
