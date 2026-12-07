# P50 GPU validation — 7 December 2026

Hardware: Lenovo ThinkPad P50, Intel Core i7-6820HQ, 32 GiB RAM, Quadro M2000M
with 4 GiB VRAM (Maxwell, compute capability 5.0), driver 580.196.11.

## Runtime and compatibility

The GPU image uses Triton 2.53.0 (NVIDIA 24.12), Python 3.12, PyTorch
2.14.0+cu126, SentenceTransformers 6.1.0, Transformers 5.20.2 and NumPy 1.26.4.
The CPU comparison uses Triton 2.74.0 (NVIDIA 26.10), PyTorch 2.14.0+cpu and
NumPy 2.5.3, with the same SentenceTransformers and Transformers versions.

The pinned Google EmbeddingGemma2 revision is
`914f7f89142e33e77833254d9c9b90c3cef7303b`; output is normalized FP32 with 256
dimensions. No prefixes are added by the server. Both deployments load the same
cached weights offline. No quantization, BF16, ONNX or TensorRT conversion is used.

A direct CUDA check confirmed that PyTorch includes `sm_50` kernels and executes
an FP32 matrix multiplication on `cuda:0`. Triton loaded its Python model instance
on GPU 0 and reached READY. This verifies this particular hardware/software
combination; Maxwell remains below NVIDIA's officially supported Triton 24.12
GPU floor. The deployment lowers Triton's admission threshold explicitly.

## Small document comparison

Twelve existing French RadioFrance transcript chunks were selected from the
previous profiling input file (read without modifying that project), prefixed
with `title: none | text: `. Lengths are 1,045–1,416 characters including the
prefix, or 257–360 tokens. Each pass submitted the twelve inputs twice: 24
requests, one text per request, eight requests in flight. Both deployments used
one model instance, four CPU threads, maximum batch size 4 and a 2,000 µs queue
delay. Models were loaded and short requests completed before measurement.

CPU and GPU passes ran sequentially on the same P50, without a concurrent image
build. Times include the async gRPC client, SSH tunnel, queueing, tokenization,
inference and binary responses; they exclude model startup and database writes.
The server/runtime versions differ as required for Maxwell compatibility, so
these are deployment comparisons rather than an isolated GPU-kernel benchmark.

| Pass | CPU seconds | CPU texts/s | GPU seconds | GPU texts/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 11.376 | 2.11 | 3.885 | 6.18 |
| 2 | 10.858 | 2.21 | 3.823 | 6.28 |
| 3 | 11.460 | 2.09 | 3.900 | 6.15 |

Median throughput: **CPU 2.11/s; GPU 6.18/s**, approximately **2.93×** faster.

This small sample is a validation result, not a full-catalogue forecast or a
claim of optimal batch size. Longer inputs and different length distributions
can change throughput and memory use.

## Correctness and batching

Every response was finite FP32, shape `[1, 256]`, and unit normalized. Compared
with CPU reference vectors, the largest coordinate difference was
`2.9709190130233765e-7`; minimum cosine similarity was `0.9999999403953552`.
Each 24-request pass needed six or seven encoder executions (3.43–4.0 texts per
execution), confirming that Triton combined queued requests.

Live error checks passed: blank input returned INVALID_ARGUMENT while a concurrent
valid request succeeded; a two-text request returned `[2, 256]`; a request above
the configured batch limit was rejected. Requests are not retried automatically.

GPU utilization was sampled at 87% during a pass. Observed GPU memory was about
1.3 GiB after loading and 1.8 GiB after the initial document test; these are samples,
not peak measurements. GPU power/energy telemetry is disabled for the P50 because
its counters are unavailable; CPU metrics and inference statistics remain enabled.

## Development and cleanup

Pyright reported zero errors or warnings. All 18 unit tests passed (4 shared,
8 HTTP and 6 Triton); lockfile, patch formatting and GPU Compose checks passed.
The existing HTTP and CPU Triton image source-directory collision was also fixed:
only installed packages enter the Triton runtime, avoiding a `triton/` namespace
that shadows PyTorch's optional GPU kernel package.

The final GPU image ID is
`sha256:9b58cf3a686d453a440a4687c5cc789aad2d3d9db08e4fd3e84834d0f42278ba`.
Docker reports 20.26 GB logical image size; shared layers make this different
from incremental disk use. Image-size reduction is separate future work.

Test containers and the SSH validation tunnel were stopped after validation.
Airflow and the RadioFrance pipeline have not been connected to this server.

Diagnostic JSON reports and reference vectors are under `/tmp/embeddingserver-p50-*`
on the development laptop; CPU reference inputs originated on the P50. These
temporary files are not part of the committed project.

## T480s CPU comparison

A subsequent matching test ran on the ThinkPad T480s (Intel Core i7-8650U),
using the rebuilt CPU Triton image, version 2.74.0, and the same locked CPU
inference dependencies and model profile. The original local image needed the
already-implemented import-path fix before it could start. No source changes
were required for this comparison.

The same twelve documents, two repetitions per pass, four encoder threads,
maximum batch size 4, 2,000 µs queue delay and eight concurrent requests were
used. Short requests warmed the loaded model before three sequential passes.
The T480s client used loopback; the earlier P50 tests included the SSH tunnel.

| Pass | T480s CPU seconds | T480s CPU texts/s |
| --- | ---: | ---: |
| 1 | 22.293 | 1.08 |
| 2 | 23.265 | 1.03 |
| 3 | 25.603 | 0.94 |

Median T480s throughput was **1.03/s**, making the P50 GPU approximately
**5.99× faster** on this sample. The earlier 2.93× figure compares the GPU
with the P50's own CPU.

T480s CPU outputs passed the same finite FP32, shape, normalization and vector
comparison checks. Maximum coordinate difference from the P50 CPU reference was
`1.043081283569336e-7` (approximately 1.04e-7); minimum cosine similarity was
`0.9999999403953552`. Each pass required six executions, four texts per execution.

The T480s was running its normal desktop workload. Throughput decreased across
the three passes, so these are measurements under current laptop conditions,
not a controlled thermal/power benchmark or a full-show forecast. The local
validation container was stopped afterward. Raw measurements are saved in
`/tmp/embeddingserver-t480s-cpu-document-passes.json`.
