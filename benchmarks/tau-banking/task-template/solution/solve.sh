#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

python3 - <<'PYEOF'
import json
import os
import urllib.request

request = urllib.request.Request(
    "http://localhost:8000/exec",
    data=json.dumps({"command": "python3 /app/oracle.py", "cwd": "/app", "timeout": 300}).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["TAU_VERIFIER_TOKEN"]},
    method="POST",
)
with urllib.request.urlopen(request, timeout=310) as response:
    result = json.load(response)
if result.get("stdout"):
    print(result["stdout"], end="")
if result.get("stderr"):
    print(result["stderr"], end="")
if result.get("returncode") != 0:
    raise SystemExit(result.get("returncode", 1))
PYEOF
