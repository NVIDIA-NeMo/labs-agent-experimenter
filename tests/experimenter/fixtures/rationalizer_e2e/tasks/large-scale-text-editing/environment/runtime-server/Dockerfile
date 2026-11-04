# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

ARG SIDECAR_IMAGE=ubuntu:22.04
FROM ghcr.io/astral-sh/uv:latest AS uv

FROM ${SIDECAR_IMAGE}
COPY --from=uv /uv /mcp-uv
WORKDIR /mcp
COPY pyproject.toml server.py ./
RUN if ! command -v uv >/dev/null 2>&1; then cp /mcp-uv /usr/local/bin/uv; fi && /mcp-uv sync --no-dev
ENTRYPOINT ["/mcp/.venv/bin/python", "server.py"]
