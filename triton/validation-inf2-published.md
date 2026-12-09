# Published Triton Inf2 image validation — 9 December 2026

## Publication

The manually dispatched [GitHub workflow](https://github.com/philippegabriel/embeddingserver/actions/runs/48320523305)
compiled the pinned model on a CPU runner, built and checked the serving image,
then published both tags:

- `ghcr.io/philippegabriel/embeddingserver:triton.inf2-latest`
- `ghcr.io/philippegabriel/embeddingserver:triton.inf2-26adf896cb3a32d048e3f5825b475f04c314dab2`

Both resolve to digest
`sha256:c4e3b145cc4a97bb942daa17d67da295b7fb2cc40eaee855b7e244bf98e7a374`.
Compilation and saving took 150.538 seconds. The TorchScript artifact is
564,141,352 bytes. All 48 tokenizer ID/mask comparisons passed; CPU wrapper
maximum coordinate difference was 1.4528632164001465e-7.

The serving image contains neither Transformers nor SentenceTransformers.
It bundles the compiled model, tokenizer and profile, and requires no Hugging
Face token, model download or compilation at startup. Source tests, type checking,
Compose configuration and the actual bundled two-worker launcher passed in CI.
The workflow does not provision AWS resources or run accelerator inference.

Initial workflow runs exposed runner UID, CLI include-filter and compiler log
working-directory differences from the P50. The successful workflow defines the
compiler user with the runner UID, downloads the complete pinned snapshot, and
runs the offline compiler from its writable output directory.

## Separate hardware test

A one-off `inf2.xlarge` Spot instance in `eu-west-2a` pulled the commit-specific
tag anonymously from GHCR. Its digest matched the publication. The host used
AMI `ami-06fa582d7b4fb8180` (Neuron PyTorch 2.9 / Ubuntu 24.04).

Configuration: pinned `google/embeddinggemma-2` revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`, FP32, normalized 256-dimensional
vectors, compiled batch 4 × 384 tokens. The server container had an 8 GiB memory
limit, four-vCPU limit, read-only root filesystem and writable temporary
filesystem. Only SSH was exposed through the temporary security group;
HTTP/gRPC/metrics stayed on loopback. A 45-minute automatic shutdown with
instance termination was configured and verified before testing.

The same published image was tested first with one worker (a test-only launcher
CORE_COUNT override), then with its unchanged default of two workers. Both used
the same model artifact, driver, container limits, reference texts and client.

## Numerical and protocol checks

Both configurations passed:

| Check | Result |
|---|---:|
| Frozen independent reference chunks | 12 |
| Input token lengths, including special tokens | 257–360 |
| Maximum absolute coordinate difference from CPU reference | 4.172325134277344e-7 |
| Minimum cosine similarity | 1.0 at FP32 precision |
| Maximum deviation from unit norm | 4.76837158203125e-7 |
| Partial batch sizes | 1, 2, 3 and 4 |
| Overlength input | rejected with HTTP 400 / INVALID_ARG |

No input is silently truncated. Accuracy checks cover twelve independent
examples; repeated throughput inputs do not add independent accuracy coverage.

## Throughput

The HTTP client ran on the same EC2 instance over loopback, with eight concurrent
requests. Each scenario has three passes; the table shows real input count
divided by the median pass duration. Internally duplicated padding rows are not
counted. Each pass repeats the twelve reference texts 40 or 200 times.

| Real chunks per pass | Texts per request | One core, chunks/s | Two cores, chunks/s |
|---:|---:|---:|---:|
| 480 | 1 | 82.74 | 126.13 |
| 480 | 4 | 85.03 | 143.63 |
| 2,400 | 1 | 83.29 | 117.80 |
| 2,400 | 4 | 85.07 | **139.30** |

The sustained four-text-request result improves by approximately 64% when using
both cores. EC2 instance-hour billing is unchanged. At the observed Spot quote
of $0.1917/hour, the arithmetic compute-only cost at 139.30 chunks/s is about
$0.38 per million chunks, excluding startup, idle time, storage and network costs.
This is an estimate for this workload, not an invoice or full-pipeline cost.

Timing includes HTTP transport, tokenization, dynamic batching, inference and
response handling. It excludes image pull, startup, compilation, database work
and wide-area network latency. The prior approximately 115 chunks/s direct
Neuron benchmark used another serving path; this same-image one/two-worker
comparison is the controlled measure of adding the second core.

Neuron monitoring confirmed physical-core use: the baseline process executed on
core 0 while core 1 remained idle. In the two-worker run, separate PIDs executed
on cores 0 and 1; peak observed utilization was approximately 88.3% and 88.4%.
Both named Triton workers were present in the Neuron process inventory.

Per-pass durations and checks are saved in
[results.json](benchmarks/inf2-published-20261209/results.json).
Full local evidence, including reference vectors, the client script, container
records, Neuron monitoring and logs, is retained under
`triton/benchmarks/inf2-published-20261209/`. Raw evidence is retained locally;
only the compact result JSON and report are committed.

## Limits

This remains the fixed 384-token experiment. These rates do not establish
throughput for 8192-token inputs or for the production RadioFrance pipeline.
The CPU and Quadro implementations remain unchanged. Longer compiled input
shapes and routing need separate implementation and validation.

## Cleanup

Instance `i-046654b61dbe0fe0f` launched at 14:24:18 UTC. Termination was requested
at 14:34:56 UTC after evidence was copied locally. AWS subsequently confirmed
`terminated`; root volume `vol-092eb7c77f38cb2ec` no longer exists and security
group `sg-0777cb3b663e27213` was deleted. The temporary local SSH private key and
public key were removed. Test containers had already stopped before termination.
No AWS credentials or Hugging Face token were sent to the worker.
