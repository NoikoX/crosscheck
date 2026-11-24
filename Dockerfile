FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.3 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first, so code changes don't reinstall them. The "data" group is for
# scripts/quickstart.py, which downloads a HotpotQA sample.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group data --no-install-project

COPY src ./src
COPY config ./config
COPY scripts ./scripts
RUN uv sync --locked --no-dev --group data

# Download the ONNX models into the image, so a container starts without downloading.
RUN python -m crosscheck.retrieval.local_models

EXPOSE 8000
CMD ["uvicorn", "crosscheck.api.main:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
