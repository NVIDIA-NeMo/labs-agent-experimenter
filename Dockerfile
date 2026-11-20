# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.13.2-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.14 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_COMPILE_BYTECODE=0 uv sync --frozen --no-dev --no-editable

FROM python:3.13.2-slim AS runtime

LABEL com.nvidia.experimenter.openshell-runtime="manifest-v5"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    iproute2 \
    nftables \
    rsync \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system sandbox \
    && useradd --system --gid sandbox --create-home --home-dir /home/sandbox --shell /bin/bash sandbox \
    && mkdir -p /workspace/experimenter \
    && chown -R sandbox:sandbox /workspace \
    && touch /etc/experimenter-container

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uv

ENV HOME=/home/sandbox \
    PATH="/app/.venv/bin:$PATH" \
    XDG_CACHE_HOME=/workspace/experimenter/cache

WORKDIR /workspace
USER sandbox
