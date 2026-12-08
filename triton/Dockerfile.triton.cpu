# Same locked CPU encoder as the HTTP prototype; NVIDIA supplies the scheduler.
FROM python:3.12-slim-trixie AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1
WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_NO_CACHE=0 uv sync --locked --no-default-groups --group model --no-install-project

FROM dependencies AS application
COPY README.md /app/README.md
COPY src /app/src
COPY cpu/src /app/cpu/src
COPY triton/src /app/triton/src
RUN uv pip install --no-deps --target /app/project .

FROM nvcr.io/nvidia/tritonserver:26.10-py3@sha256:ebabbe491822f6d861c7c86a14f7f2fca2080416a3ad0f663506033a95630ea1 AS triton

# Retain the matching ABI without the CUDA toolkit or unrelated inference backends.
FROM ubuntu:24.04@sha256:b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3 libpython3.12 libarchive13t64 libb64-0d \
        libcurl4t64 libgomp1 libnuma1 libssl3t64 libxml2 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=triton /opt/tritonserver/bin /opt/tritonserver/bin
COPY --from=triton /opt/tritonserver/lib /opt/tritonserver/lib
COPY --from=triton /opt/tritonserver/backends/python /opt/tritonserver/backends/python
COPY --from=triton /opt/tritonserver/LICENSE /opt/tritonserver/TRITON_VERSION /opt/tritonserver/NVIDIA_Deep_Learning_Container_License.pdf /opt/tritonserver/
# These two small libraries are linked by Triton even for CPU-only models.
COPY --from=triton /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13.4.92 /usr/local/lib/libcudart.so.13
COPY --from=triton /usr/lib/x86_64-linux-gnu/libdcgm.so.4.7.1 /usr/local/lib/libdcgm.so.4
COPY --from=triton /usr/share/doc/cuda-cudart-13-4/copyright /usr/share/doc/cuda-cudart-13-4/copyright
COPY --from=triton /usr/share/doc/libdcgm/copyright /usr/share/doc/libdcgm/copyright
RUN ldconfig
ENV PATH=/opt/tritonserver/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tritonserver/lib:/usr/local/lib
# Only installed packages belong in the runtime; triton/ sources shadow a GPU library.
COPY --from=dependencies /app/.venv/lib/python3.12/site-packages /app/.venv/lib/python3.12/site-packages
COPY --from=application /app/project /app/project
ENV PYTHONPATH=/app/project:/app/.venv/lib/python3.12/site-packages \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_CACHE=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /app
RUN /usr/bin/python3 -c "import ctypes; ctypes.CDLL('/opt/tritonserver/lib/libtritonserver.so'); from transformers import PreTrainedModel"
USER 10001:10001
EXPOSE 8000 8001 8002
ENTRYPOINT ["/usr/bin/python3", "-m", "embeddingserver_triton.launch"]
