FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_CACHE=/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}"
COPY pyproject.toml uv.lock README.md /app/
RUN uv sync --locked --no-default-groups --group model --group cpu --no-install-project
COPY src /app/src
COPY cpu/src /app/cpu/src
COPY triton/src /app/triton/src
RUN uv sync --locked --no-default-groups --group model --group cpu --no-editable \
    && rm -rf /app/src /app/cpu /app/triton
# Build sources named triton must not shadow PyTorch's optional kernel library.
RUN python -c "from transformers import PreTrainedModel"
USER 10001:10001
EXPOSE 8000
CMD ["embeddingserver", "--host", "0.0.0.0", "--port", "8000"]
