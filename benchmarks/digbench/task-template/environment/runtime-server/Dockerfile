# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM ghcr.io/astral-sh/uv:0.9.14 AS uv
FROM python:3.13-slim

COPY --from=uv /uv /uvx /bin/

WORKDIR /opt/digbench
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY client.py server.py ./

ENV PATH="/opt/digbench/.venv/bin:${PATH}"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["python", "server.py"]
