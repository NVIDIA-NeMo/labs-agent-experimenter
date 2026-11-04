# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM ghcr.io/astral-sh/uv:0.9.14 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

ARG TAU2_BENCH_REPO="https://github.com/sierra-research/tau2-bench.git"
ARG TAU2_BENCH_REF="fc0055dc4e0a316c3f83133267fbd6faaa770992"

ENV TAU2_BENCH_ROOT=/opt/tau2-bench
ENV TAU2_DATA_DIR=/opt/tau2-bench/data
ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:${PATH}"

COPY pyproject.toml uv.lock ./

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && git init "${TAU2_BENCH_ROOT}" \
    && git -C "${TAU2_BENCH_ROOT}" remote add origin "${TAU2_BENCH_REPO}" \
    && git -C "${TAU2_BENCH_ROOT}" fetch --depth=1 origin "${TAU2_BENCH_REF}" \
    && git -C "${TAU2_BENCH_ROOT}" checkout --detach FETCH_HEAD \
    && ln -s "${TAU2_BENCH_ROOT}" /app/tau2-bench \
    && uv sync --frozen --no-dev --no-editable \
    && apt-get purge -y --auto-remove git \
    && rm -rf /var/lib/apt/lists/*

COPY server.py exec_endpoint.py ./
COPY task_config.json verifier_config.json evaluate.py oracle.py ./

EXPOSE 8000

CMD ["python3", "server.py"]
