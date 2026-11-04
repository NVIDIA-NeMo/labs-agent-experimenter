# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP surface for one rate-governed DiG-bench game session."""

from client import MoveResult, StartResult, runtime_from_environment
from fastmcp import FastMCP

mcp = FastMCP("digbench-runtime")
runtime = runtime_from_environment()


@mcp.tool()
def start_game() -> StartResult:
    """Start this task's only game session and return its description and initial state."""
    return runtime.start_game()


@mcp.tool()
def make_move(action: str) -> MoveResult:
    """Submit one action; rejected actions return the unchanged state with invalid_action=true."""
    return runtime.make_move(action)


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)
