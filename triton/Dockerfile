# Same locked CPU encoder as the HTTP prototype; NVIDIA supplies the scheduler.
FROM python:3.12-slim-trixie AS encoder
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md /app/
RUN uv sync --locked --no-default-groups --group model --no-install-project
COPY src /app/src
COPY cpu/src /app/cpu/src
COPY triton/src /app/triton/src
RUN uv sync --locked --no-default-groups --group model --no-editable

FROM nvcr.io/nvidia/tritonserver:26.10-py3@sha256:ebabbe491822f6d861c7c86a14f7f2fca2080416a3ad0f663506033a95630ea1
COPY --from=encoder /app /app
ENV PYTHONPATH=/app/.venv/lib/python3.12/site-packages \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_CACHE=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /app
USER 10001:10001
EXPOSE 8000 8001 8002
ENTRYPOINT ["/usr/bin/python3", "-m", "embeddingserver_triton.launch"]
