# Compact Triton images — 7 December 2026

Both Triton images were rebuilt and tested on the same machines used for the
initial validation: CPU on the ThinkPad T480s and CUDA on the ThinkPad P50.

## Measured image sizes

These are Docker's logical image sizes in decimal GB, excluding model weights:

| Image | Previous bytes | Compact bytes | Previous GB | Compact GB | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 17,971,545,877 | 1,346,487,697 | 17.97 | 1.35 | 92.5% |
| GPU | 20,264,646,334 | 7,319,690,421 | 20.26 | 7.32 | 63.9% |

The previous full GPU image contained about 3.1 GiB of CUDA toolkit files and a
2.0 GiB native PyTorch Triton backend that this application never uses. The
separately installed Python inference environment added another 6.5 GiB, including
its own locked CUDA libraries. Development tools, other system components and
DCGM diagnostic/proxy libraries contributed additional overhead.

Deleting files from a child of the full NVIDIA image would retain their bytes in
its parent layers. Instead, the new multi-stage builds copy only needed components
into fresh runtime bases. This follows the component-copying approach described
in [NVIDIA's custom-container guide](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2510/user-guide/docs/customization_guide/compose.html).

## Build layout

1. A dependency stage installs the selected inference group from `uv.lock`.
   A BuildKit cache mount retains uv downloads on the build host, outside the image.
2. An application stage builds and installs the project into `/app/project`,
   without reinstalling dependencies. Its separate runtime layer is about 36 KB.
3. A pinned NVIDIA donor image supplies Triton's server, shared libraries, Python
   backend and license notices. Other backends, SDK headers, compilers, examples
   and diagnostic tools stay in the build image.
4. The CPU runtime starts from pinned Ubuntu 24.04. The GPU runtime starts from
   pinned NVIDIA CUDA 12.6.3 **base**, without the development toolkit. Small
   required system packages are installed without recommendations or apt lists.

The CPU runtime retains the small CUDA runtime and DCGM shared libraries linked
by the NVIDIA Triton binary, even though the model runs entirely on CPU. The GPU
runtime uses the complete, unchanged PyTorch CUDA dependency group. No framework
packages or compiled architecture support were manually stripped. The remaining
GPU image size is dominated by those dependencies (about 6.9 GB).

Application-only changes can reuse the large dependency layer. Source files and
README changes are copied after dependency installation, so they do not invalidate
that layer. Both Dockerfiles require BuildKit; the documented Compose builds work
on the tested hosts, including their existing Compose fallback when buildx is absent.

Triton versions are unchanged: CPU 2.74.0 / NVIDIA 26.10, GPU 2.53.0 / NVIDIA 24.12.
Python remains 3.12; model packages, revision, FP32 computation, dimensions and
normalization are unchanged. Model weights remain in the read-only host cache.
No changes were made to inference code or request/response contracts.

## Live validation

Both final images reached READY using the existing non-root, read-only Compose
settings and GPU reservation where applicable. Live checks passed for:

- Binary gRPC responses with 256 finite FP32 coordinates and unit normalization.
- Matching model identity and agreement with existing CPU reference vectors.
- Concurrent request batching: 24 requests required six encoder executions.
- Rejection of blank input while a concurrent valid request succeeded.
- Two-row requests returning shape `[2, 256]`, and rejection above the batch limit.

The same twelve 257–360-token transcript chunks were submitted twice with eight
requests in flight and a maximum batch size of four. After short warm-up requests:

| Final compact image | Seconds for 24 texts | Texts/second | Maximum coordinate difference | Minimum cosine similarity |
| --- | ---: | ---: | ---: | ---: |
| T480s CPU | 21.216 | 1.13 | 1.04e-07 | 0.9999999404 |
| P50 GPU | 3.861 | 6.22 | 2.97e-07 | 0.9999999404 |

The earlier full-image medians were 1.03/s on T480s CPU and 6.18/s on P50 GPU.
These single validation passes are consistent with those results; they do not
establish a speed improvement or constitute a full throughput benchmark. The
T480s continued running its normal desktop workload.

Pyright reported zero errors or warnings, all 18 unit tests passed, and the
lockfile and Compose configurations validated. The final application-layer
rebuild reused cached inference dependencies without downloading them again.

## Image tags and cleanup

- T480s: `embeddingserver-triton:dev` now points to the compact CPU image;
  the previous image is retained as `embeddingserver-triton:cpu-full`.
- P50: `embeddingserver-triton:gpu` now points to the compact GPU image;
  the previous image is retained as `embeddingserver-triton:gpu-full`.
- Candidate tags `cpu-small` and `gpu-small` also refer to the respective compact
  images; additional tags do not duplicate their layers.

Final CPU image ID:
`sha256:1e775eb0cc5f587112a90ef80b9fcc87f215d32fc950498e548daa70961ccbd4`.

Final GPU image ID:
`sha256:e75032e9ab848643187076fada5613fe6505ff247eef945246b808365faf41e6`.

Validation containers and the private SSH tunnel were stopped afterward. Old
images and build caches have **not** been pruned: these reductions describe the
new images, not disk space already reclaimed. A first build still needs the full
NVIDIA donor image; deploying a finished runtime image does not include that donor.

GPU telemetry is disabled in both Compose variants. The compact images include
DCGM's linked core library, but omit its diagnostics and CUDA proxy modules.
Inference and CPU metrics remain available; full DCGM GPU telemetry would require
adding matching components. Host-side `nvidia-smi` remains available on the P50.

CUDA/DCGM file paths are tied to the pinned Triton versions. When upgrading those
versions, recheck native dependencies and repeat real CPU/GPU validation.

Raw final reports are `/tmp/embeddingserver-cpu-small-final.json` and
`/tmp/embeddingserver-gpu-small-final.json` on the development laptop.
