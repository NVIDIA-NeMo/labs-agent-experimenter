# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import subprocess
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("sidecar-exec")


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value or ""


@mcp.tool()
def run(command: str, cwd: str = "/", timeout: float = 300) -> dict:
    """Run a shell command inside the sidecar runtime."""
    try:
        result = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout,
        )
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "stdout": _text(exc.stdout),
            "stderr": _text(exc.stderr) + f"\n[timeout after {timeout}s]",
            "returncode": 124,
        }


@mcp.tool()
def write_file_b64(path: str, content_b64: str, append: bool = False) -> dict:
    """Write base64-encoded bytes to a file inside the sidecar runtime."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = base64.b64decode(content_b64.encode("ascii"))
    with target.open("ab" if append else "wb") as f:
        f.write(data)
    return {"path": str(target), "bytes": len(data), "append": append}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8765)
