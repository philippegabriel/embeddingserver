# Inf2 O2 generic versus O2 transformer

Measured on 2026-12-10. Both variants compiled and passed accelerator correctness
checks. `--model-type transformer` produced only a small observed throughput
change. This experiment does not establish a repeatable performance improvement.
Stable main and the latest image remain unchanged.

## Configuration and source

The candidate adds only `--model-type transformer` to the compiler invocation.
Both variants retain the default **O2** optimization level, FP32 computation
(`--auto-cast none`), batch 4 × 384 tokens and normalized 256-dimensional output.
The compiler default model type is `generic`.

- Model: `google/embeddinggemma-2`.
- Revision: `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- Baseline source: `7eb566c065c5377eb08471dc0f665b080919f659`.
- Candidate and measurement workflow source: `9b3184e7a5d6beb27c8d7805d052b46ced3c636a`,
  branch `codex/inf2-o2-transformer`.
- [Measured build](https://github.com/philippegabriel/embeddingserver/actions/runs/48553475694).
- Candidate tag: `ghcr.io/philippegabriel/embeddingserver:triton.inf2-o2-transformer`.
- Candidate digest: `sha256:27b389aed52121b2a5e7fa34edc2e5dbb12a3af79a40212f535b6fba0cc90ea6`.
- Baseline digest: `sha256:d5a769fcd8a1dae4f2574d258cda5a488480647a391fe76871b0461296cbdc4e`.
  Anonymous registry verification confirmed that latest still points here.

The [AWS compiler reference](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/neuronx-cc/api-reference-guide/index.html)
documents the model-type option. Actual measurements here use the pinned
`neuronx-cc 2.26.6360.0+6f180f47`, torch-neuronx
`2.9.0.2.15.32035+de43f57c` and PyTorch `2.9.1+cpu`.

## Compilation

Sequential fresh containers on the same GitHub runner, four CPUs, 12 GiB memory
cap, no swap and separate compiler work directories. Generic ran first.
Time covers trace/compile/save, excluding model loading and CPU reference checks.
Memory is whole compiler-container cgroup peak, including model loading, CPU
checks, compiler children and charged file cache; it is not compiler-only RSS
or minimum required memory. One measurement per variant.

| O2 model type | Trace/compile/save | Peak container memory | Artifact bytes |
|---|---:|---:|---:|
| generic | 135.31 s | 10.29 GiB | 564,141,352 |
| transformer | 132.11 s | 10.23 GiB | 564,100,392 |

No compilation cgroup limit-pressure or OOM events occurred. Both standalone
tokenizer parity checks and CPU reference checks passed. These small compile-time
and memory differences are insufficient to infer a reliable advantage.

## Accelerator throughput

One London `inf2.xlarge` Spot instance, `i-06fc5be9b277a62e5` in eu-west-2a,
ran generic → transformer → generic. Each server used both Neuron cores, four
host CPUs and an 8 GiB container memory cap. One worker serves each core.
The HTTP client shared the instance host CPUs and used eight concurrent requests.

The same frozen 12 real French transcript chunks (257–360 tokens including
formatting/special tokens) were repeated to 2,400 texts per pass, three passes
per request size. Rates count real inputs, excluding duplicate padding rows.
Repeated texts measure serving throughput rather than semantic coverage.
Timing includes HTTP/JSON, tokenization, scheduling, accelerator inference and
client response validation. It excludes pulls, startup, compilation, WAN and DB.

| Phase | One text/request, texts/s | Four texts/request, texts/s |
|---|---:|---:|
| generic-before | 121.72 | 133.08 |
| transformer | 124.79 | 132.27 |
| generic-after | 118.22 | 130.30 |

The pooled baseline is 2,400 divided by the median of all six generic pass
durations. The candidate uses its three-pass median.

| Texts/request | O2 generic | O2 transformer | Observed change |
|---|---:|---:|---:|
| 1 | 119.26 | 124.79 | +4.63% |
| 4 | 131.19 | 132.27 | +0.82% |

Four-text request timings overlap across variants. The generic control medians
varied from 130.3 to 133.1 texts/s; transformer achieved 132.3 texts/s within
that range. One-text candidate timings also overlap individual generic timings.

**Limitation:** the final generic control reached the 8 GiB host-container cap
(`memory.events max=567`), without OOM or kills. The first generic and candidate
phases had zero limit-pressure events. This may affect the final control and
makes a small pooled speedup less persuasive. Against the first control alone,
the candidate is about 2.5% faster for one-text requests and 0.6% slower for
four-text requests. A higher-memory repeated comparison would be needed to claim
a small gain. Nothing here justifies promoting the candidate on performance.

## Correctness and resource checks

All phases passed CPU-vector agreement, finite normalized FP32 output, partial
batches 1–4 and HTTP 400 rejection of overlength inputs without truncation.
Maximum coordinate difference was `4.172325134277344e-7`; minimum cosine was
`0.9999999403953552` for transformer and `1.0` for both generic phases.
Maximum norm error was `4.76837158203125e-7` throughout.

Neuron monitoring confirmed both cores loaded and active. All numerical,
transient, model, runtime and hardware error counters stayed zero. Both models
used about 1.36 GB device memory per core. Source tests (28 tests), Pyright,
workflow shell/YAML validation and GitHub code validation passed.

## Evidence and cleanup

Compact results and compilation evidence are under
[`benchmarks/inf2-transformer-20261210/results.json`](benchmarks/inf2-transformer-20261210/results.json).
Full raw server/client logs, image inspections, runtime samples, inputs and
compilation output are retained locally in the same directory, and under
`/tmp/inf2-transformer-test`. No credentials or private SSH keys are committed.

The Spot instance is verified terminated, its root volume and temporary security
group are deleted, and ephemeral SSH keys are removed. Verification is recorded
separately in `cleanup.json`.
