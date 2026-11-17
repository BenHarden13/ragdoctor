# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# 先装依赖利用构建层缓存，再拷源码
COPY pyproject.toml uv.lock README.md ./
COPY ragdoctor/__init__.py ragdoctor/__init__.py
RUN uv sync --frozen --no-dev --no-install-project

COPY ragdoctor ./ragdoctor
COPY examples ./examples
COPY datasets ./datasets
COPY SPEC.md ./SPEC.md

RUN uv sync --frozen --no-dev \
    && uv run python datasets/cdocrag-mini/generate_dataset.py

ENV RAGDOCTOR_CACHE_DIR=/app/.ragdoctor_cache

ENTRYPOINT ["uv", "run", "ragdoctor"]
CMD ["demo", "--out", "/app/runs/demo", "--html", "/app/runs/demo_report.html"]
