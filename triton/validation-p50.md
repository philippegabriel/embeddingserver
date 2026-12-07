# P50 CPU validation — 7 December 2026

Host: ThinkPad P50, Ubuntu 24.04, Intel Core i7-6820HQ, 32 GiB RAM.
The Quadro M2000M was not used: both deployments used CPU-only PyTorch,
four encoder threads, FP32 and the same pinned normalized 256-dimensional profile.
The existing profiling report measures llama.cpp/BF16 and is a separate experiment.

Both images built on the P50, loaded the cached model offline and reached healthy
state. The HTTP check returned three vectors exactly matching the T480s reference.
Base64 output matched float output, and blank input was rejected.

The Triton check sent 12 requests with eight in flight through an SSH tunnel:

| Check | Result |
| --- | --- |
| Encoder executions (counter delta) | 2 |
| Average texts per execution | 6 |
| Maximum coordinate difference from P50 HTTP output | 1.257285475730896e-7 |
| Minimum cosine similarity | 1.0 |
| Request elapsed time, including SSH tunnel | 0.445 seconds |

Finite FP32 output and unit normalization passed. Live error checks confirmed
that a blank input failed while a concurrent valid request succeeded, two-text
requests returned [2, 256], and requests larger than the configured batch limit
were rejected. The short inputs validate behaviour; they are not a representative
transcript throughput benchmark or evidence of GPU performance.

Testing found a packaging error introduced by the source reorganisation: copying
the build-time `triton/` source directory into the runtime made PyTorch mistake
that directory for its optional GPU-kernel package of the same name. Runtime
images now omit build sources, and both Docker builds test importing
`transformers.PreTrainedModel` without loading weights. Real Triton inference
passed after this fix.

Both temporary deployments were stopped after testing. Model weights and the
existing profiling project were left unchanged. The smaller NVIDIA image variant
has not been tested; this validation used the original full 26.10 Triton base.
