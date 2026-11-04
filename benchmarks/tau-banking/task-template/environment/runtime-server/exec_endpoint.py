# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token-protected command endpoint used after the agent phase."""

import secrets
import subprocess
from collections.abc import Awaitable, Callable

from starlette.requests import Request
from starlette.responses import JSONResponse


def make_exec_handler(token: str) -> Callable[[Request], Awaitable[JSONResponse]]:
    if not token:
        raise RuntimeError("TAU_VERIFIER_TOKEN must be set before starting the runtime")

    async def exec_command(request: Request) -> JSONResponse:
        expected = f"Bearer {token}".encode()
        supplied = request.headers.get("Authorization", "").encode()
        if not secrets.compare_digest(supplied, expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)

        body = await request.json()
        command = str(body.get("command") or "")
        if not command:
            return JSONResponse({"error": "command is required"}, status_code=400)
        timeout = min(max(int(body.get("timeout", 300)), 1), 600)
        completed = subprocess.run(
            command,
            cwd=str(body.get("cwd") or "/app"),
            shell=True,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return JSONResponse(
            {
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )

    return exec_command
