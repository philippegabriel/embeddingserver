# Native AWS sequence buckets on Inf2

The server packages 384- and 1024-token variants in one TorchScript model with
AWS `torch_neuronx.bucket_model_trace` and `BucketModelConfig`. Both physical
NeuronCores load both variants. A scripted kernel chooses the smallest fitting
shape for each scheduled batch, pads IDs and masks, and rejects overlength
inputs. The HTTP contract remains `TEXT` to normalized FP32 256-dimensional
`EMBEDDINGS`; special tokens count towards the 1024-token limit.

At startup `move_trace_to_device` places the shared weights on each worker's
only visible core. Those weights stay resident between requests. Triton still
uses two independent Python workers, each reserving one physical core before
importing the Neuron runtime.

AWS references:

- [Native autobucketing](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.25.0/frameworks/torch/torch-neuronx/programming-guide/inference/autobucketing-dev-guide.html)
- [Tracing, weight placement and bucket API](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.32.0/frameworks/torch/torch-neuronx/api-reference-guide/inference/api-torch-neuronx-trace.html)
- [Compiler optimization levels](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/compiler/neuronx-cc/api-reference-guide/index.html)

## Build and numerical contract

- Model: `google/embeddinggemma-2`, revision
  `914f7f89142e33e77833254d9c9b90c3cef7303b`.
- Batch size 4, FP32, 256 dimensions, normalized outputs.
- `--auto-cast none --target inf2 --model-type transformer --optlevel 1`.
- Native bucket compilation uses CPU HLO tracing. The two compiler invocations
  are serialized by a build-only `flock` launcher; the AWS SDK is unmodified.
- The workflow bounds the compiler at 14 GiB RAM, 16 GiB including swap, four CPUs.
  Default O2 compilation exceeded the memory budget, even with serialized jobs
  and transformer-specific optimizations. O1 was chosen to keep compilation on
  the standard GitHub CPU runner. The resulting configuration has lower measured throughput, as shown below.
- Local native compilation took 124.7 seconds and produced a 1,092,846,890-byte
  TorchScript artifact. The CPU wrapper agreed with SentenceTransformers within
  `1.53e-7`; 72 tokenizer ID/mask comparisons and scripted bucket boundary checks
  passed. Compilation alone does not validate accelerator inference.

## Hardware test method

One London `inf2.xlarge` Spot worker ran the old published 384-token image and
then the new bucketing implementation. Both used two NeuronCores, four-text
HTTP requests and eight concurrent requests over host loopback. Each throughput
scenario has three passes; rates are the median texts per second.

The reference contains 12 frozen podcast chunks (257–360 tokens), plus six
synthetic repeated-word fixtures of exactly 383, 384, 385, 512, 949 and 1024
tokens. The synthetic fixtures exercise shapes, not representative long-text
semantics. Repeating the frozen texts measures serving throughput, not extra
semantic coverage. The mixed case replaces 24 of 2400 short texts with long
fixtures (1%); any batch containing a long input uses the 1024-token bucket.

Checks cover every reference alone and in partial/mixed batches of 1–4 texts,
row ordering, finite normalized vectors, agreement with CPU, explicit rejection
of a 1025-token input, concurrent invalid-request isolation, and truthful
`max_tokens: 1024` metadata. Rates include HTTP serialization, tokenization,
scheduling, inference and reference comparison. They exclude compilation,
image pull/startup, WAN transfer and database writes.

## Preflight results

The old image was
`triton.inf2-26adf896cb3a32d048e3f5825b475f04c314dab2`. The preflight used the
published bucket artifact from image `triton.inf2-302fdec7cbff991fccd9de9303324aeb7e070be2`
with the startup weight-placement source from commit `a38f81b` mounted read-only.
It therefore validates that code and artifact together, rather than claiming
that the original branch image already contained the placement fix.

| Workload | Old 384-only image | Native buckets, preflight |
|---|---:|---:|
| Short texts, 2400 per pass | 146.29/s | 102.96/s |
| Long fixtures, 160 per pass | Unsupported | 29.76/s |
| Mixed, 2400 per pass, 1% long | Unsupported | 94.13/s |

All preflight correctness checks passed: maximum coordinate difference
`3.87e-7`, minimum cosine similarity `0.99999994`, maximum normalization error
`5.36e-7`. Neuron monitoring confirmed both compiled models on both physical
cores and peak device use of 2,020,071,888 bytes (1.88 GiB) per core. Peak
utilization was 92.8% and 93.7%.

Short-input throughput is about 30% below the previous single-shape build.
The new image adds longer-input support and native shared-weight dispatch;
this experiment does not isolate the contribution of compiler optimization,
weight separation or dispatch overhead to that difference.

## Final published image

The final self-contained image was built from `main` commit
`a38f81b06f041f27520e5310f2a7ba2a3f52e850` and passed the complete HTTP
validation without source bind mounts:

- Image: `ghcr.io/philippegabriel/embeddingserver:triton.inf2-a38f81b06f041f27520e5310f2a7ba2a3f52e850`.
- Public alias: `ghcr.io/philippegabriel/embeddingserver:triton.inf2-latest`.
- Tested digest: `sha256:6483da9cc1347baf3302729649ebafcdcc974eca5be8bb31f1b86d436310b0f4`.
- The public latest tag was independently checked against that digest.
- [Successful compile/build/publication workflow](https://github.com/philippegabriel/embeddingserver/actions/runs/48370776404).

| Workload | Final published image |
|---|---:|
| Short texts | 102.60/s |
| Long fixtures | 29.76/s |
| Mixed, 1% long | 94.19/s |

All final checks passed. Maximum coordinate difference was `3.87e-7`, minimum
cosine similarity `0.99999994`, and maximum normalization error `5.36e-7`.
Both bucket executables were recorded on each core. Peak device memory was
again 1.88 GiB/core; peak utilization was 93.2% and 94.1%. Neuron reported zero
numerical, model, runtime, transient or hardware execution errors.

GitHub's CPU compilation took 67.9 seconds, with exact agreement for its CPU
wrapper reference cases. This differs from the laptop compilation timing and
small CPU rounding difference reported above; the hardware test used the same
frozen laptop reference vectors throughout. Pyright and all 29 lightweight
shared/CPU/Triton tests passed.

The worker was terminated after the final test. AWS confirmed its root volume
was deleted, and the temporary SSH security group was removed. The temporary
SSH identity was also deleted. No AWS resources from this test remain running.

Full per-pass timings and compact validation evidence are in
[`benchmarks/inf2-buckets-20261209/results.json`](benchmarks/inf2-buckets-20261209/results.json).
Raw logs, frozen references and container/Neuron diagnostics remain alongside
that file locally, outside this commit.

