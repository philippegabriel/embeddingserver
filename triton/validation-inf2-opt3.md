# Inf2 O2 versus O3: single 384-token model

Measured on 2026-12-10. Both configurations compiled, published and passed
accelerator correctness tests. The small throughput differences do not establish
a reliable O3 advantage; the stable O2 source and latest image remain unchanged.
No `--model-type transformer` change was included in this experiment.

## Source and publication

- Stable source: `7eb566c065c5377eb08471dc0f665b080919f659` (`main`).
- Experimental source: `2213e0725623950edc892e9cc7bd802f1052c8e9` (`opt3`).
- The `opt3` branch differs from main by exactly one line, adding `--optlevel 3`.
- Measurement workflow: `codex/opt3-build-measurements`, commit `6006f39`.
  It checks out the opt3 source, compiles both variants sequentially on the same
  runner, records memory, and publishes the experimental image. Its workflow
  instrumentation is separate from the single-setting source branch.
- [Successful build](https://github.com/philippegabriel/embeddingserver/actions/runs/48545702255).
- Experimental aliases: `ghcr.io/philippegabriel/embeddingserver:opt3` and
  `ghcr.io/philippegabriel/embeddingserver:triton.inf2-opt3`.
- O3 digest: `sha256:deaf8ab28baf42c71d9e77288c90fb43fc27288c94820eefb908d0533a562663`.
- O2 digest: `sha256:d5a769fcd8a1dae4f2574d258cda5a488480647a391fe76871b0461296cbdc4e`.
  Registry verification confirmed that `triton.inf2-latest` still points to O2.
- Image source-revision labels were checked against their intended source.

## Fixed configuration

Both variants use `google/embeddinggemma-2`, revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`, FP32 (`--auto-cast none`),
normalized 256-dimensional output and compiled shape batch 4 × 384 tokens.
`--model-type` is omitted, preserving the compiler default `generic`.
Weights remain embedded using the tracing API default. O2 is the compiler
optimization default; O3 is explicitly selected. Both serving images use the
same two-worker configuration, one replica per physical NeuronCore.

Compiler: `neuronx-cc 2.26.6360.0+6f180f47`; PyTorch `2.9.1+cpu`;
`torch-neuronx 2.9.0.2.15.32035+de43f57c`. The complete pinned version list is
retained with the compilation evidence.

[AWS documents](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/neuronx-cc/api-reference-guide/index.html)
O2 as the default balance between compile time and execution performance; O3
may improve execution but can require more compilation time and host memory.
That is a possibility, not a guarantee for this graph and compiler release.

## Compilation time and peak memory

Both runs used the same GitHub Ubuntu 24.04 runner (AMD EPYC 7763), the same
compiler image, four CPUs, a 12 GiB container cap and no swap. Each ran in a fresh
container with a separate compiler work directory. O2 ran first, followed by O3.

| Optimization | Trace-and-save time | Peak container memory | Saved artifact bytes |
|---|---:|---:|---:|
| OPT2 | 187.19 s | 9.77 GiB | 564,141,352 |
| OPT3 | 185.61 s | 10.14 GiB | 564,141,352 |

Time measures tracing, compilation and saving; it excludes model loading and CPU
reference checks. Memory is the whole compiler-container cgroup `memory.peak`,
including loading, CPU checks, compiler children and charged file cache. It is
not compiler-only RSS or the minimum required RAM. No cgroup OOM or limit-pressure
events occurred. The two serialized models have equal sizes but different SHA256
values; both hashes are retained in the evidence.

There was one compilation measurement per variant. The 1.58-second timing
difference is below 1% and should not be interpreted as an established compile
speedup. O3's observed memory peak was about 3.9% higher.

## Same-host accelerator benchmark

One `inf2.xlarge` Spot instance in London (`eu-west-2a`),
`i-0a554f48141dcb2e5`, ran O2 → O3 → O2. The repeat control checks drift without
mixing results from different hosts. Server containers used four CPUs, 8 GiB
memory, both Neuron cores and HTTP loopback. The client shared the host CPUs.
No source files were mounted into the server images; immutable digests were used.

The reference contains 12 real transcript chunks, 257–360 tokens including the
input formatting and special tokens. Each timing pass repeats these to 2,400
texts. Three passes are measured for each request size, with eight concurrent
requests and sizes 1 and 4. Startup and the initial correctness checks precede
timing. Rates count real inputs, excluding internal duplicate padding rows.
Repeated texts measure throughput, not additional semantic coverage.

| Run | One-text requests, chunks/s | Four-text requests, chunks/s |
|---|---:|---:|
| opt2-before | 118.70 | 131.41 |
| opt3 | 123.94 | 132.09 |
| opt2-after | 118.54 | 127.09 |

For a combined O2 control, pool the six pass durations from before and after;
compute 2,400 divided by their median. O3 uses its three-pass median:

| Texts/request | Combined O2 chunks/s | O3 chunks/s | O3 change |
|---|---:|---:|---:|
| 1 | 118.62 | 123.94 | +4.49% |
| 4 | 130.21 | 132.09 | +1.45% |

Timings include HTTP/JSON, tokenization, scheduling, device inference and client
response shape/finite-value validation. They exclude image pulls, model startup,
compilation, WAN transfers and database commits. This is serving throughput,
not an isolated accelerator-kernel benchmark. Both cores were verified loaded
and active through Neuron monitoring.

## Correctness

All three runs passed comparison against the same frozen CPU vectors, partial
batches of 1–4, finite normalized FP32 output, and HTTP 400 rejection of overlength
input without truncation. In every run, maximum coordinate difference was
`4.172325134277344e-7`, minimum cosine similarity was `1.0` at FP32 precision,
and maximum unit-norm deviation was `4.76837158203125e-7`.
Numerical, transient, model, runtime and hardware execution error counters stayed
zero. Raw client output, server logs, generated configuration, image inspections,
Neuron samples and runtime memory events are retained for all three runs.

## Interpretation and next experiment

O3's pooled four-text rate is only about 1.5% above O2. The two O2 control medians
span 127.1–131.4 chunks/s, and individual pass timings overlap across variants.
The one-text result is about 4.5% higher, but its individual timings also overlap
and only three O3 passes were collected. These observations do not establish a
repeatable gain warranting a change to the stable default. They also do not prove
that O3 can never help; this result applies to this model, shape and toolchain.

A separate `--model-type transformer` experiment would be appropriate next,
changing that setting alone and retaining the same control protocol. Nothing
from this experiment was merged into main or promoted to latest.

## Evidence and cleanup

Compact machine-readable results:
[`benchmarks/inf2-opt3-20261210/results.json`](benchmarks/inf2-opt3-20261210/results.json).
The same directory retains compilation logs and source variants, host settings,
registry metadata and the frozen hardware benchmark inputs and client script.
No credentials or private SSH key are included.

AWS confirmed the instance is terminated and its root volume no longer exists.
The temporary SSH security group was deleted, and the local temporary private
SSH key and public-key file were removed. No AWS resources from this experiment
remain running. Cleanup identifiers are retained in `cleanup.json`.

The compact results, registry metadata, compilation summary and this report are
versioned on the measurement branch. Full raw logs and benchmark sources remain
locally alongside them, outside the commit; no compiled weights are committed.
