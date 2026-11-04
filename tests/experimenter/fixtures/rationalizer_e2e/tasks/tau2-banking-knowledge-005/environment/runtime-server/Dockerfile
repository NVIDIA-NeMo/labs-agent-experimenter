# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim

WORKDIR /app

ARG TAU2_BENCH_REPO="https://github.com/sierra-research/tau2-bench.git"
ARG TAU2_BENCH_REF="8ebb7499622fc2be9b9d510d6f7a7653461f4f29"

ENV TAU2_BENCH_ROOT=/opt/tau2-bench
ENV TAU2_DATA_DIR=/opt/tau2-bench/data
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && git init "${TAU2_BENCH_ROOT}" \
    && git -C "${TAU2_BENCH_ROOT}" remote add origin "${TAU2_BENCH_REPO}" \
    && git -C "${TAU2_BENCH_ROOT}" fetch --depth=1 origin "${TAU2_BENCH_REF}" \
    && git -C "${TAU2_BENCH_ROOT}" checkout --detach FETCH_HEAD \
    && pip install --no-cache-dir uv "${TAU2_BENCH_ROOT}[knowledge]" "fastmcp>=3.0" \
    && apt-get purge -y --auto-remove git \
    && rm -rf /var/lib/apt/lists/*

COPY server.py ./
COPY task_config.json verifier_config.json evaluate.py oracle.py ./

EXPOSE 8000

CMD ["python3", "server.py"]
