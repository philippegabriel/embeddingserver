# Archived experiment: two Inf2 sequence lengths at O1 and O2

Experiments measured on 2026-12-09; source reverted to the single-384-token
implementation on 2026-12-10. This document retains the findings from both
384/1024-token implementations. The independent O2 branch was never merged into
`main`. No accelerator inference was rerun as part of the revert.

## Purpose and decision

We tried supporting inputs longer than 384 tokens without compiling every request
at the larger shape. Both variants selected the smallest shape fitting the longest
input in a scheduled batch. Each of the two physical NeuronCores held both shapes;
we did not dedicate one core to short inputs and the other to long inputs.

Both variants passed their accelerator correctness checks, but both were slower
than the original single-shape model. Independently compiled O2 models also used
substantially more host RAM. We therefore restored the existing single-shape
implementation and will bound transcript chunks upstream using exact tokenizer
counts. Here, 384 tokens is our chosen compiled shape, including special tokens;
it is not an AWS recommendation or a hardware limit.

The revert changes source, tests and build configuration. It does not rebuild
images, change GHCR tags, delete the independent experiment branch, or deploy a
server. The last published `triton.inf2-latest` image was the native O1 variant;
that tag must not be mistaken for a freshly published single-shape image.

## Shared inference contract

- Model: `google/embeddinggemma-2`, pinned revision
  `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- FP32 computation, normalized 256-dimensional output, batch size 4.
- Triton accepts already formatted text and adds no query/document prefixes.
- Standalone tokenizer with special tokens included; overlength input is rejected,
  never silently truncated. Partial batches duplicate a valid row to reach four
  inputs, then discard the duplicate outputs.
- Two independent Triton Python backend workers, one per physical NeuronCore.
- The runtime uses compiled TorchScript with Neuron operators. Compilation uses
  SentenceTransformers/Transformers on a CPU build host; serving does not.

## Native AWS buckets: O1

Source: `a38f81b06f041f27520e5310f2a7ba2a3f52e850`, with results recorded in
`4b70b4d`. AWS `torch_neuronx.bucket_model_trace` and `BucketModelConfig`
packaged two executables, shared weights and a scripted selection kernel in one
TorchScript model. `move_trace_to_device` placed shared weights on each worker's
visible core at startup, avoiding per-request weight transfers.

Compiler flags were `--auto-cast none --target inf2 --model-type transformer
--optlevel 1`. Native dual-bucket O2 compilation exceeded the 14 GiB RAM budget,
even after serializing compiler invocations and enabling transformer-specific
optimizations. A build-only `flock` wrapper serialized AWS compiler subprocesses;
it was not part of the serving runtime. O1 enabled compilation on the standard
GitHub CPU runner with four CPUs, 14 GiB RAM and 16 GiB RAM plus swap.

Local native compilation took 124.7 seconds and produced a 1,092,846,890-byte
TorchScript artifact. The published GitHub build compiled in 67.9 seconds.
Tokenizer ID/mask parity, scripted bucket boundaries and CPU wrapper agreement
passed before accelerator testing.

Published image:
`ghcr.io/philippegabriel/embeddingserver:triton.inf2-a38f81b06f041f27520e5310f2a7ba2a3f52e850`

Digest: `sha256:6483da9cc1347baf3302729649ebafcdcc974eca5be8bb31f1b86d436310b0f4`.

[Native build and publication](https://github.com/philippegabriel/embeddingserver/actions/runs/48370776404).

An initial London Spot comparison measured 146.29 short texts/s for the old
single-shape image versus 102.96/s for native O1. Final self-contained published
image validation measured 102.60 short texts/s, 29.76 long fixture texts/s and
94.19 mixed texts/s. That final test used no server source bind mounts.
Maximum coordinate difference from the CPU reference was `3.87e-7`, minimum
cosine similarity `0.99999994`, and maximum normalization error `5.36e-7`.
Both shapes were recorded on both cores, with peak device use of 1.88 GiB/core
and utilization of 93.2% and 94.1%. Execution error counters remained zero.

## Independently compiled models: O2

Source: `4f14aae4e4a244b08683b5d1c5fbee4488fcb78a`, on
`codex/inf2-independent-build`. A three-job GitHub workflow compiled the 384-token
model, compiled the 1024-token model independently, then assembled and published
one serving image containing both. Each runtime worker loaded two separate model
and weight sets, choosing a model by the longest input in its batch.

Both models used `--auto-cast none --target inf2 --model-type transformer
--optlevel 2`, CPU HLO tracing and `inline_weights_to_neff=False`.
The independent jobs resolved the dual-bucket build memory problem; this did
not imply improved accelerator throughput.

Before the GitHub build, standalone 1024-token O2 compilation on the ThinkPad P50
succeeded in 748.63 seconds with four CPUs. It reached the 14 GiB RAM cap and
used about 618.5 MiB swap, with no OOM kills. The artifact was 1,133,795,256 bytes;
CPU wrapper versus SentenceTransformers maximum coordinate difference was
`1.10e-7`. This compilation-only test did not itself validate hardware inference.
The subsequent published image was tested on real Inf2 hardware as described below.

Published image:
`ghcr.io/philippegabriel/embeddingserver:triton.inf2-4f14aae4e4a244b08683b5d1c5fbee4488fcb78a`

Digest: `sha256:060ddc0a267fbd16f6fc9f81e23cc54daa7b3dec7658ed6e8d593dc2b80a5faa`.

[Independent three-job build and publication](https://github.com/philippegabriel/embeddingserver/actions/runs/48411708191).

## Controlled same-host comparison

The table below uses a later complete comparison of all three published images
on the same London (`eu-west-2`) `inf2.xlarge` On-Demand instance. A preceding Spot
worker was reclaimed; its partial measurements are not mixed into this table.
All images ran sequentially with both cores, four server CPUs, a 12 GiB server
container limit, four texts per HTTP request and eight concurrent requests.
Each rate is texts divided by the median duration of three passes.

| Implementation | Short chunks/s | Long fixtures/s | Mixed texts/s, 1% long |
|---|---:|---:|---:|
| Original single 384-token model, default O2 (`26adf896`) | 147.83 | Unsupported | Unsupported |
| Native 384/1024 buckets, explicit O1 (`a38f81b`) | 103.21 | 29.68 | 93.68 |
| Independent 384/1024 models, explicit O2 (`4f14aae`) | 75.50 | 24.27 | 69.82 |

The short workload repeats 12 real podcast transcript chunks (257–360 tokens)
to 2,400 texts/pass. Long throughput uses synthetic repeated-word fixtures of
385, 512, 949 and 1,024 tokens, repeated to 160 texts/pass. The mixed workload
contains 2,400 texts/pass, replacing 24 with long inputs. A mixed batch containing
a long input uses 1,024 tokens for every row. These long fixtures exercise shapes,
not representative long-text semantic content; repetition measures throughput,
not additional semantic coverage.

All returned vectors were checked against frozen FP32 CPU references. Timings
include HTTP/JSON, tokenization, scheduling, inference and reference comparison.
They exclude image pull/startup, compilation, WAN transfer and database writes.
The Triton response cache was disabled; no server source files were mounted.

### O2 correctness, memory and activity

The independent image passed finite normalized FP32 256-dimensional output,
individual boundaries at 383/384/385/512/949/1024 tokens, partial batches of 1–4,
mixed-length row ordering, explicit rejection at 1025 tokens and concurrent
invalid-request isolation. Both control images passed their supported contracts.
Independent O2 maximum coordinate difference was `4.47e-7`, minimum cosine
similarity `0.99999994`, maximum normalization error `4.77e-7`.

| Resource observation | Native O1 | Independent O2 |
|---|---:|---:|
| Peak host container RAM | 3.38 GiB | 10.27 GiB |
| Representative steady host RAM sample | 1.77 GiB | 9.51 GiB |
| Peak device memory per core | 1.88 GiB | 2.87 GiB |

Both distinct O2 model UUIDs were present on each physical core; both cores
reached about 96.4% utilization. Numerical, transient, model, runtime and hardware
execution error counters remained zero in the successful run.

An 8 GiB host container limit was insufficient for independent O2: the kernel
confirmed a memory-cgroup OOM killed a Python backend worker during startup.
Readiness briefly succeeded, but inference returned HTTP 500 with
`Stub process 'embedding_0' is not healthy.` With 12 GiB, all checks passed and
OOM counters remained zero. These tests do not establish the minimum working
RAM limit. Host RAM and accelerator memory are separate budgets.

## Interpretation and provenance

Native O1 was about 30% slower than the single-shape baseline on short inputs.
Independent O2 was about 27% slower than native O1 and 49% slower than the baseline.
Both cores were active, so an idle core did not explain the regression.

This was not an isolated comparison of optimization level or routing overhead.
The original fast build used default embedded weights and default O2, without
`--model-type transformer`. Independent O2 explicitly separated weights and
selected transformer-specific compilation. Native O1 used shared-weight bucket
packaging. These differences prevent assigning the regression to one cause.

The original implementation and reports can be recovered from the Git commits
above. The native O1 report and compact JSON were committed at `4b70b4d`; the
independent O2 hardware report and JSON were read from the experimental worktree
and consolidated into this document before reverting. Untracked raw evidence and
unrelated benchmark work have been left untouched. The temporary AWS workers,
root volumes, security group and SSH identity were removed after measurement;
this revert starts no AWS resources.

This report supersedes the two-model serving/build instructions. The restored
single-model runtime accepts at most 384 tokens including special tokens; it
retains two NeuronCore workers, each loading the same single model.
