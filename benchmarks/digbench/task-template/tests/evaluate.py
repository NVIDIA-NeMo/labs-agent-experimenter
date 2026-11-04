# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score an authoritative DiG-bench runtime state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def score_state(payload: dict[str, Any], expected_game: str) -> tuple[dict[str, float], dict[str, Any]]:
    if payload.get("game") != expected_game:
        raise ValueError(f"Runtime game {payload.get('game')!r} does not match {expected_game!r}")
    state = payload.get("state")
    if not isinstance(state, dict):
        raise ValueError("Runtime log is missing a state object")
    level = state.get("level")
    max_level = state.get("max_level")
    status = state.get("status")
    if not isinstance(level, int) or not isinstance(max_level, int) or max_level < 1:
        raise ValueError("Runtime state has invalid level metadata")
    completed = status == "completed"
    levels_beaten = max_level if completed else max(0, level - 1)
    rewards = {
        "reward": float(completed),
        "levels_beaten": float(levels_beaten),
        "progress": levels_beaten / max_level,
    }
    result = {
        "status": "scored",
        "game": expected_game,
        "game_status": status,
        "done": bool(state.get("done")),
        "level": level,
        "max_level": max_level,
        "levels_beaten": levels_beaten,
        "api_calls": payload.get("api_calls"),
        "step_index": payload.get("step_index"),
        "rewards": rewards,
    }
    return rewards, result


def write_outputs(*, state_path: Path, expected_game: str, reward_path: Path, result_path: Path) -> None:
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Runtime log must contain a JSON object")
        rewards, result = score_state(payload, expected_game)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        rewards = {"reward": 0.0, "levels_beaten": 0.0, "progress": 0.0}
        result = {"status": "invalid-runtime-state", "game": expected_game, "error": str(exc), "rewards": rewards}
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.write_text(json.dumps(rewards, indent=2), encoding="utf-8")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-game", required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--reward", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    write_outputs(
        state_path=args.state,
        expected_game=args.expected_game,
        reward_path=args.reward,
        result_path=args.result,
    )


if __name__ == "__main__":
    main()
