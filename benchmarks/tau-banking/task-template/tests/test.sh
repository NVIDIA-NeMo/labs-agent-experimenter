#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

python3 - <<'PYEOF'
from __future__ import annotations

import json
import os
from pathlib import Path
import urllib.request


LOG_DIR = Path("/logs/verifier")
REWARD_PATH = LOG_DIR / "reward.txt"
RESULT_PATH = LOG_DIR / "result.json"


def write_result(result: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    reward = float(result.get("reward", 0.0))
    REWARD_PATH.write_text(str(reward), encoding="utf-8")
    RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")


def failure(status: str, note: str) -> dict:
    return {
        "status": status,
        "reward": 0.0,
        "used_tau2_evaluator": False,
        "reward_info": {"reward": 0.0, "info": {"note": note}},
        "note": note,
    }


try:
    command = (
        "python3 /app/evaluate.py "
        "--config /app/verifier_config.json "
        "--runtime-log /logs/agent/tau3_runtime_state.json "
        "--reward /tmp/tau2_reward.txt "
        "--result /tmp/tau2_result.json"
    )
    if Path("/solution/solve.sh").exists():
        command += " --skip-nl-assertion"
    command += (
        " && printf '\\n__TAU2_RESULT__\\n'"
        " && cat /tmp/tau2_result.json"
        " && printf '\\n__TAU2_REWARD__\\n'"
        " && cat /tmp/tau2_reward.txt"
    )
    request = urllib.request.Request(
        "http://localhost:8000/exec",
        data=json.dumps({"command": command, "cwd": "/app", "timeout": 300}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["TAU_VERIFIER_TOKEN"]},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=310) as response:
        execution = json.load(response)
    if execution.get("returncode") != 0:
        write_result(
            failure(
                "sidecar_verifier_error",
                str(execution.get("stderr") or "Tau2 sidecar verifier failed."),
            )
        )
    else:
        stdout = str(execution.get("stdout") or "")
        _, result_marker, remainder = stdout.partition("__TAU2_RESULT__")
        result_text, reward_marker, reward_text = remainder.partition("__TAU2_REWARD__")
        if not result_marker or not reward_marker:
            raise ValueError("Tau2 sidecar verifier returned malformed output.")
        result = json.loads(result_text.strip())
        if float(result.get("reward", 0.0)) != float(reward_text.strip()):
            raise ValueError("Tau2 sidecar reward and result disagree.")
        write_result(result)
except Exception as exc:
    write_result(failure("sidecar_verifier_transport_error", str(exc)))
PYEOF
