# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed adapter for the DiG-bench MCP runtime."""

from __future__ import annotations

import json
from typing import NotRequired, Protocol, TypedDict, cast


class GameState(TypedDict):
    """Game-independent state exposed by every packaged DiG-bench task."""

    observation: str
    level: int
    max_level: int | None
    lives_left: int | None
    steps_remaining: int | str | None
    status: str
    done: bool
    legal_actions: list[str]
    mode: NotRequired[str]
    creative_toggle: NotRequired[str | None]
    creative_toggle_available: NotRequired[bool | None]
    creative_unavailable_reason: NotRequired[str | None]
    transition: NotRequired[str]


class StartResult(TypedDict):
    """Result of starting the task's one game session."""

    task_description: str
    state: GameState


class MoveResult(TypedDict):
    """Result of one game action; rejected actions preserve the current state."""

    state: GameState
    invalid_action: bool


class RawDigbenchTool(Protocol):
    """Text-or-structured MCP surface provided by NOOA."""

    async def start_game(self) -> object: ...

    async def make_move(self, action: str) -> object: ...


def _decode_object(payload: object, tool_name: str) -> dict[str, object]:
    if isinstance(payload, str):
        stripped = payload.strip()
        if not stripped:
            raise RuntimeError(f"{tool_name} failed: empty MCP response")
        if not stripped.startswith("{"):
            raise RuntimeError(f"{tool_name} failed: {stripped}")
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            raise RuntimeError(f"{tool_name} returned malformed JSON: {stripped}") from None
    else:
        decoded = payload
    if not isinstance(decoded, dict):
        raise TypeError(f"{tool_name} returned {type(decoded).__name__}, expected an object")
    return decoded


class DigbenchRuntime:
    """Return typed dictionaries while NOOA 0.0.9 exposes MCP results as text."""

    def __init__(self, tool: RawDigbenchTool) -> None:
        self._tool = tool

    async def start_game(self) -> StartResult:
        """Start the single game session and return its description and initial state."""
        return cast(StartResult, _decode_object(await self._tool.start_game(), "start_game"))

    async def make_move(self, action: str) -> MoveResult:
        """Submit one action and return its typed state envelope and validity."""
        return cast(MoveResult, _decode_object(await self._tool.make_move(action=action), "make_move"))
