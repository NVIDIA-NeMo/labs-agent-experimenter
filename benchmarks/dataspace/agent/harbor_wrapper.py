# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor adapter for the repository-owned Dataspace baseline."""

import fnmatch
import shlex
import tempfile
from pathlib import Path

from harbor import AgentContext, BaseAgent, BaseEnvironment

AGENT_DIR = Path(__file__).parent
PROMPT_PATH = "/logs/agent/instruction.md"
TRACES_DIR = "/workspace/traces"
EXCLUDED = {"__pycache__", ".git", ".venv", ".env", "traces", "artifacts", "Dockerfile.runtime"}


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "dataspace-nooa"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        result = await environment.exec(f"mkdir -p /app {TRACES_DIR} && chmod 0777 /app {TRACES_DIR}", user="root")
        if result.return_code:
            raise RuntimeError(result.stderr or result.stdout)
        for entry in AGENT_DIR.iterdir():
            if entry.name in EXCLUDED or fnmatch.fnmatch(entry.name, ".env.*"):
                continue
            if entry.is_file():
                await environment.upload_file(entry, f"/app/{entry.name}")
            elif entry.is_dir():
                await environment.upload_dir(entry, f"/app/{entry.name}")
        result = await environment.exec(
            "cd /app && UV_PROJECT_ENVIRONMENT=/installed-agent/venv "
            "UV_PYTHON_INSTALL_DIR=/installed-agent/python /installed-agent/bin/uv sync --frozen"
        )
        if result.return_code:
            raise RuntimeError(f"Could not install Dataspace baseline: {result.stderr or result.stdout}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        values = dict(self.extra_env)
        if self.model_name:
            values["AUT_MODEL_NAME"] = self.model_name
        with tempfile.TemporaryDirectory(prefix="dataspace-prompt-") as temporary:
            prompt = Path(temporary) / "instruction.md"
            prompt.write_text(instruction, encoding="utf-8")
            await environment.upload_file(prompt, PROMPT_PATH)
        result = await environment.exec(
            "/installed-agent/venv/bin/python /app/main.py "
            f"--prompt-file {shlex.quote(PROMPT_PATH)} --trace-path {shlex.quote(f'{TRACES_DIR}/trace.jsonl')}",
            env=values,
        )
        context.metadata = {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.return_code}
        if result.return_code:
            raise RuntimeError(f"Dataspace agent failed: {result.stderr or result.stdout}")
