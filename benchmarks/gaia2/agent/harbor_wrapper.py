# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor adapter for the repository-owned GAIA2 baseline."""

import asyncio
import fnmatch
import shlex
import tempfile
from pathlib import Path

from harbor import AgentContext, BaseAgent, BaseEnvironment

AGENT_DIR = Path(__file__).parent
TRACES_DIR = "/workspace/traces"
PROMPT_PATH = "/logs/agent/instruction.md"
EXCLUDED = {"__pycache__", ".git", ".venv", ".env", "traces", "artifacts"}


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "gaia2-nooa"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        result = await environment.exec(f"mkdir -p {TRACES_DIR} && chmod 0777 {TRACES_DIR}", user="root")
        if result.return_code != 0:
            raise RuntimeError(f"Could not create trace directory: {result.stderr or result.stdout}")
        for entry in AGENT_DIR.iterdir():
            if entry.name in EXCLUDED or fnmatch.fnmatch(entry.name, ".env.*"):
                continue
            if entry.is_file():
                await environment.upload_file(entry, f"/app/{entry.name}")
            elif entry.is_dir():
                await environment.upload_dir(entry, f"/app/{entry.name}")
        for attempt in range(3):
            result = await environment.exec("cd /app && UV_HTTP_TIMEOUT=300 uv sync --frozen")
            if result.return_code == 0:
                return
            if attempt < 2:
                await asyncio.sleep(10)
        raise RuntimeError(f"Could not install GAIA2 baseline: {result.stderr or result.stdout}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        runtime_url = next(
            (server.url for server in environment.task_env_config.mcp_servers if server.name == "are" and server.url),
            None,
        )
        if runtime_url is None:
            raise RuntimeError("Task does not expose the are MCP server")
        environment_values = {**self.extra_env, "GAIA2_RUNTIME_URL": runtime_url}
        if self.model_name:
            environment_values["AUT_MODEL_NAME"] = self.model_name
        with tempfile.TemporaryDirectory(prefix="gaia2-prompt-") as temporary:
            prompt = Path(temporary) / "instruction.md"
            prompt.write_text(instruction, encoding="utf-8")
            await environment.upload_file(prompt, PROMPT_PATH)
        result = await environment.exec(
            "cd /app && uv run --frozen python -m main "
            f"--prompt-file {shlex.quote(PROMPT_PATH)} --trace-path {shlex.quote(f'{TRACES_DIR}/trace.jsonl')}",
            env=environment_values,
        )
        context.metadata = {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.return_code}
        if result.return_code != 0:
            raise RuntimeError(f"GAIA2 agent failed: {result.stderr or result.stdout}")
