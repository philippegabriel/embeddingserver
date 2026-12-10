# Inf2 baseline O2 versus O3 with transformer model type

Measured 2026-12-10. Both configurations passed accelerator correctness tests.
The observed throughput changes are small and overlap ordinary pass variation;
there is no convincing performance reason to change the stable default.

## Configuration and publication

Baseline: default O2 optimization and default generic model type. Candidate:
`--optlevel 3 --model-type transformer`. Both use FP32 (`--auto-cast none`),
batch 4 × 384 tokens, normalized 256-dimensional vectors, the same tracing path
and two serving replicas, one per physical NeuronCore.

- Model `google/embeddinggemma-2`, revision
  `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- Baseline source `7eb566c065c5377eb08471dc0f665b080919f659`.
- Candidate source `78a381bf28b6d30f58f585d160051d4022c22eb3` on
  `codex/inf2-o3-transformer`. Only the compiler invocation changes in serving
  source; the branch also contains the measurement workflow and this report.
- [Measured build](https://github.com/philippegabriel/embeddingserver/actions/runs/48560002781).
- Candidate tag `ghcr.io/philippegabriel/embeddingserver:triton.inf2-o3-transformer`.
- Candidate digest `sha256:ff0446a352c82f723623d3f55a3c41e8df0a0abe384fd03095071e7e0188c718`.
- Baseline digest `sha256:d5a769fcd8a1dae4f2574d258cda5a488480647a391fe76871b0461296cbdc4e`.
  Registry checks verified source labels and that latest still points to baseline.
- Pinned compiler `neuronx-cc 2.26.6360.0+6f180f47`, torch-neuronx
  `2.9.0.2.15.32035+de43f57c`, PyTorch `2.9.1+cpu`.

## Compilation time and memory

Sequential fresh containers on one GitHub runner, four CPUs, 12 GiB memory cap,
no swap and separate work directories; baseline compiled first. Time measures
trace/compile/save and excludes model loading and CPU reference checks. Memory
is whole-container cgroup peak, including loading, checks, compiler children and
charged file cache, rather than compiler-only RSS or minimum required memory.
There is one measurement per variant.

| Configuration | Trace/compile/save | Peak container memory | Artifact bytes |
|---|---:|---:|---:|
| Baseline O2 generic | 189.89 s | 10.24 GiB | 564,141,352 |
| O3 transformer | 183.68 s | 10.32 GiB | 564,100,392 |

No compilation limit-pressure or OOM events occurred. Tokenizer parity and CPU
reference checks passed for both variants. Small timing differences from a
single measurement should not be treated as established compilation speedups.

## Same-host throughput

One `inf2.xlarge` Spot instance in London (eu-west-2a), `i-03d8036333fd03afa`,
ran baseline → candidate → baseline using immutable image digests. Both cores
were active in all phases. Servers used four host CPUs and **12 GiB memory with
swap disabled**, raised from the previous experiment's 8 GiB cap for both
variants. The client shared host CPUs and used HTTP loopback.

The frozen reference is 12 real French transcript chunks, 257–360 tokens with
formatting and special tokens. Each timed pass repeats these to 2,400 texts;
there are three passes per request size and eight concurrent requests. Rates
count real inputs, excluding internal duplicate padding rows. Timings include
HTTP/JSON, tokenization, scheduling, inference and client shape/finite checks.
Pulls, startup, compilation, WAN and database commits are excluded. Repeated
inputs measure serving throughput, not broader semantic quality.

| Phase | One text/request, texts/s | Four texts/request, texts/s |
|---|---:|---:|
| generic-before | 120.63 | 132.91 |
| transformer | 120.69 | 133.03 |
| generic-after | 120.36 | 130.72 |

For the combined baseline, pool the six O2 durations and divide 2,400 by their
median. Candidate rates use the median of three passes.

| Texts/request | Baseline O2 | O3 transformer | Observed change |
|---|---:|---:|---:|
| 1 | 120.49 | 120.69 | +0.17% |
| 4 | 130.98 | 133.03 | +1.57% |

The candidate's pass durations overlap those of the controls. Its four-text rate
(133.0/s) is almost identical to the first baseline (132.9/s); the pooled
advantage mainly reflects the slower final baseline (130.7/s). The one-text
pooled difference is only 0.2%. These results do not establish a repeatable gain.
This is a separate host/run from earlier O3-generic and O2-transformer tests;
small differences across those experiments should not be ranked as reliable.

## Correctness and memory checks

All phases passed CPU-vector agreement, finite normalized FP32 output, partial
batches 1–4 and overlength HTTP 400 rejection without truncation. Maximum
coordinate difference was `4.172325134277344e-7`. Minimum cosine was
`0.9999999403953552` for candidate and `1.0` for controls; maximum norm deviation
was `4.76837158203125e-7` throughout.

All runtime memory-pressure, OOM and kill counters were zero, including the
final control. Peak server-container memory was about 6.52 GiB, 6.50 GiB and
8.02 GiB for the three phases. Neuron monitoring confirmed both cores loaded
and active, with zero numerical, transient, model, runtime or hardware errors.
Device memory was about 1.36 GB per core. Pyright, all 28 source tests, workflow
syntax checks, GitHub code validation and bundled image checks passed.

## Evidence and cleanup

[Compact results](benchmarks/inf2-o3-transformer-20261210/results.json) include
all timing samples, compilation measurements, correctness checks and core
activity. Raw evidence is retained locally in the same directory and under
`/tmp/inf2-o3-transformer-test`. Only compact evidence is committed; no credentials
or private keys are included. Main and latest remain unchanged.

The Spot instance is verified terminated, its root disk and temporary security
group are deleted, and ephemeral SSH keys are removed. Verification is retained
in `cleanup.json`.
