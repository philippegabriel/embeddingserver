# Image publishing and deployment

## Publish on demand

In GitHub Actions, select **Build container images**, choose the branch and
variant (`cpu`, `triton.cpu`, `triton.quadroM2000M`, or `all`), and run it.
The workflow runs type checking and unit tests before publishing Linux AMD64
images to `ghcr.io/philippegabriel/embeddingserver`.

Each successful build publishes `<variant>-<full commit SHA>`. Builds of `main`
also update `<variant>-latest`; builds from other branches never move `latest`.
The run summary records the published tags and image digest. An image digest
provides an immutable identifier; commit tags identify the source revision but a
rebuild can produce a different digest if unpinned OS packages change.

No Hugging Face token or model weights are required during image builds. The
workflow authenticates to GHCR with its own `GITHUB_TOKEN` and `packages: write`.
It uses BuildKit's per-variant GitHub cache. GPU images can be built on CPU
runners, but real CUDA inference still requires a separate GPU validation.
The Quadro variant retains the existing CUDA 12.6/Maxwell-compatible runtime;
it is not a new optimized image for modern EC2 GPUs.

New GHCR packages can be private. For anonymous downloads, change the package
visibility to public in GitHub's package settings. Otherwise run `docker login
ghcr.io` using a credential allowed to read that package. GHCR credentials are
separate from `HF_TOKEN`.

## Pull and start

Run from the repository root on a Linux AMD64 Docker host:

```bash
mkdir -p "${HOME}/.cache/huggingface/hub"
# Optional: use a published full commit SHA instead of the default latest.
# export EMBEDDING_IMAGE_TAG=<full-commit-sha>
# Optional, when model authentication is required:
# export HF_TOKEN=<provided-securely>

docker compose -f cpu/compose.cpu.yaml pull
docker compose -f cpu/compose.cpu.yaml up -d --no-build --wait --wait-timeout 1800
```

For Triton CPU, substitute `-f triton/compose.triton.cpu.yaml`. For the P50 GPU,
use both `-f triton/compose.triton.cpu.yaml` and
`-f triton/compose.triton.quadroM2000M.yaml`. GPU hosts also need a working NVIDIA
driver and NVIDIA Container Toolkit. Stop Triton CPU before starting GPU: they
share the same service and ports.

Compose pulls a missing image by default. Use `pull` explicitly to refresh a
moving `latest` tag. `--no-build` ensures deployment never falls back to building
on the target host. Stop with the same Compose arguments followed by `down`;
the host model cache remains intact.

## First startup and model cache

Before the HTTP server or Triton starts, shared preparation checks the pinned
revision's configuration, tokenizer and weight files, including every shard in a
safetensors index. An incomplete snapshot triggers `hf download` for that exact
revision. CLI download output is captured so authentication diagnostics cannot
leak into startup logs. Startup logs distinguish cache reuse and download.
Readiness succeeds only after preparation and model loading finish.

The cache mount is writable and persistent. Create it as the user who will own
it; set `EMBEDDING_UID` and `EMBEDDING_GID` if that user is not 1000:1000.
The rest of the container filesystem remains read-only, apart from `/tmp`.
A fresh EC2 instance downloads weights on its first start. Preserving or attaching
an existing cache volume avoids subsequent downloads; terminating an instance
with an ephemeral cache loses that cache.

A complete cache needs no network access. This startup check detects missing
files, not arbitrary file corruption; the model loader performs its own checks.
Failures stop startup and require a manual restart after fixing the cause.
Compose gives the model 30 minutes of health-check startup grace, and the example
wait command allows 30 minutes too. Increase the wait allowance for a slower
connection; a timeout does not imply the download process has been stopped.

## EC2: inject the Hugging Face token

AWS-specific retrieval stays outside the container. Give the instance an IAM
role allowing `secretsmanager:GetSecretValue` for the regional `HF_TOKEN` secret
(and `kms:Decrypt` if its encryption key requires that permission). Do not store
AWS access keys on the instance. The two currently configured regions are
`eu-west-2` and `us-east-1`.

With AWS CLI installed on the host, retrieve the token without printing it:

```bash
set +x
export AWS_REGION=eu-west-2
HF_TOKEN="$(aws secretsmanager get-secret-value \
  --region "$AWS_REGION" --secret-id HF_TOKEN \
  --query SecretString --output text)" || exit 1
export HF_TOKEN
[ -n "$HF_TOKEN" ] || exit 1
# Run the desired Compose pull/up commands above in this shell.
unset HF_TOKEN
```

The container receives `HF_TOKEN` through its environment. Users with Docker
administrative access can inspect container environments, so treat that access
as privileged. Do not print `docker compose config` with the token exported,
enable shell tracing, commit the token, or place it in an image build argument.
The container does not call AWS and needs no AWS SDK or credentials.

## Local development builds

Build explicitly when testing source changes, without downloading the registry
image over the local build:

```bash
docker compose -f cpu/compose.cpu.yaml build
docker compose -f cpu/compose.cpu.yaml up -d --pull never --no-build
```

Use the equivalent Triton Compose arguments for the other variants. Local builds
use the same image name as the selected published tag; use a distinct
`EMBEDDING_IMAGE_TAG=dev` to distinguish local builds from published releases.
