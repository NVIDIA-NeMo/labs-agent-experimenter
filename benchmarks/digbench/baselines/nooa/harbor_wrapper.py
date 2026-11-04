# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harbor adapter for the DiG-bench NOOA baseline."""

import asyncio
import fnmatch
import glob
import json
import logging
import os
import shlex
import shutil
import tempfile
from pathlib import Path

from harbor import AgentContext, BaseAgent, BaseEnvironment

logger = logging.getLogger(__name__)
AGENT_DIR = Path(__file__).parent
TRACES_DIR = "/workspace/traces"
TRACE_PATH = f"{TRACES_DIR}/trace.jsonl"
REMOTE_PROMPT_PATH = "/logs/agent/instruction.md"
COLLECTED_ARTIFACTS_DIR = "/logs/artifacts"
INSTALL_ATTEMPTS = 3
EXCLUDE = {"eval-and-optimize", "__pycache__", ".git", ".uv", ".venv", ".env", "traces", "artifacts"}
EXCLUDE_GLOB = {"output.*", ".env.*"}


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "digbench-nooa"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Upload and install the locked agent during Harbor's public setup phase."""
        trace_dir = await environment.exec(f"mkdir -p {TRACES_DIR} && chmod 0777 {TRACES_DIR}", user="root")
        if trace_dir.return_code != 0:
            raise RuntimeError(f"Could not create trace directory: {trace_dir.stderr or trace_dir.stdout}")

        for entry in AGENT_DIR.iterdir():
            if entry.name in EXCLUDE or any(fnmatch.fnmatch(entry.name, pattern) for pattern in EXCLUDE_GLOB):
                continue
            if entry.is_file():
                await environment.upload_file(entry, f"/app/{entry.name}")
            elif entry.is_dir():
                await environment.upload_dir(entry, f"/app/{entry.name}")

        proc = None
        for attempt in range(1, INSTALL_ATTEMPTS + 1):
            proc = await environment.exec(
                "cd /app && UV_HTTP_TIMEOUT=300 uv sync --frozen && uv run --frozen python -c 'import mcp, nooa'"
            )
            if proc.return_code == 0:
                return
            logger.warning(
                "uv sync attempt %s/%s failed: %s",
                attempt,
                INSTALL_ATTEMPTS,
                (proc.stderr or proc.stdout)[-500:],
            )
            if attempt < INSTALL_ATTEMPTS:
                await asyncio.sleep(10)
        assert proc is not None
        raise RuntimeError(f"Agent installation failed: {proc.stderr or proc.stdout}")

    @staticmethod
    def _parse_trace_metrics(traces_dir: str) -> dict[str, int]:
        metrics = {"n_input_tokens": 0, "n_output_tokens": 0, "n_cache_tokens": 0}

        def count(attributes: dict[str, dict[str, object]], key: str) -> int:
            value = attributes.get(key, {})
            raw = value.get("intValue", value.get("doubleValue", 0))
            if not isinstance(raw, int | float | str):
                raise TypeError(f"Invalid token count for {key}: {raw!r}")
            return int(raw)

        paths = glob.glob(f"{traces_dir}/**/*.jsonl", recursive=True)
        if not paths:
            raise FileNotFoundError(f"No JSONL traces found under {traces_dir}")
        for path in paths:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                data = json.loads(line)
                for resource in data.get("resourceSpans", []):
                    for scope in resource.get("scopeSpans", []):
                        for span in scope.get("spans", []):
                            attributes = {item["key"]: item["value"] for item in span.get("attributes", [])}
                            if attributes.get("openinference.span.kind", {}).get("stringValue") != "LLM":
                                continue

                            metrics["n_input_tokens"] += count(attributes, "llm.token_count.prompt")
                            metrics["n_output_tokens"] += count(attributes, "llm.token_count.completion")
                            metrics["n_cache_tokens"] += count(attributes, "llm.token_count.prompt_details.cache_read")
        return metrics

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        runtime_url = None
        for server in environment.task_env_config.mcp_servers:
            if server.name == "digbench-runtime":
                runtime_url = server.url
                break
        if not runtime_url:
            raise RuntimeError("Task does not expose the digbench-runtime MCP server")

        runtime_env = dict(self.extra_env)
        runtime_env["DIGBENCH_RUNTIME_URL"] = runtime_url
        model_name = self.model_name or os.environ.get("AUT_MODEL_NAME")
        if model_name:
            runtime_env["AUT_MODEL_NAME"] = model_name

        prompt_root = Path(tempfile.mkdtemp(prefix="digbench-prompt-"))
        try:
            prompt_path = prompt_root / "instruction.md"
            prompt_path.write_text(instruction, encoding="utf-8")
            await environment.upload_file(prompt_path, REMOTE_PROMPT_PATH)
            proc = await environment.exec(
                "cd /app && uv run --frozen python -m main "
                f"--prompt-file {shlex.quote(REMOTE_PROMPT_PATH)} --trace-path {shlex.quote(TRACE_PATH)}",
                env=runtime_env,
            )
        finally:
            shutil.rmtree(prompt_root, ignore_errors=True)

        trace_root = tempfile.mkdtemp(prefix="digbench-traces-")
        metrics_error = None
        try:
            await environment.download_dir(TRACES_DIR, trace_root)
            metrics = self._parse_trace_metrics(trace_root)
            context.n_input_tokens = metrics["n_input_tokens"]
            context.n_output_tokens = metrics["n_output_tokens"]
            context.n_cache_tokens = metrics["n_cache_tokens"]
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            metrics_error = f"Trace metrics unavailable: {type(exc).__name__}: {exc}"
            logger.warning(metrics_error)
        finally:
            shutil.rmtree(trace_root, ignore_errors=True)
        context.metadata = {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.return_code,
            "metrics_error": metrics_error,
        }
        if proc.return_code != 0:
            raise RuntimeError(f"Agent process failed with exit code {proc.return_code}: {proc.stderr or proc.stdout}")
