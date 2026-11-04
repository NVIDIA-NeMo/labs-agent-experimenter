# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# The whole task environment, built once and referenced by every task through
# [environment].docker_image. NOOA is baked in rather than installed during
# Harbor setup, so per-trial setup stays near zero and only a cached image build
# pays. The pinned revision must match the workspace root pyproject.toml; a test
# asserts it.

FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.14 /uv /bin/uv

# `uv pip install --system` rather than `uv sync`: there is no project here, just
# one pinned dependency going into the image's own interpreter.
RUN uv pip install --system --no-cache \
    "nooa[tracing] @ https://github.com/NVIDIA-NeMo/labs-OO-Agents/archive/54fe49c1d2360643439c287e9a25d9bf3178df2e.tar.gz#sha256=20aa98fc75f814f7127d4df9d005bc4ae740e32fec0c8b5284e6746a003c82c1"

WORKDIR /app
RUN groupadd --gid 10001 smoke-agent \
    && useradd --uid 10001 --gid smoke-agent --create-home --shell /usr/sbin/nologin smoke-agent \
    && mkdir -p /workspace/artifacts /workspace/traces /app/data \
    && chown -R smoke-agent:smoke-agent /app /workspace/artifacts /workspace/traces
COPY --chown=smoke-agent:smoke-agent records.json /app/data/records.json
USER smoke-agent
