# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor wrapper that uploads the mutable GAIA2 LangChain source."""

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
EXCLUDE = {"__pycache__", ".git", ".uv", ".venv", ".env", "traces", "artifacts"}
MODEL_ENV = ("INFERENCE_API_KEY", "INFERENCE_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL")


def _attribute_int(attributes: dict, key: str) -> int:
    value = attributes.get(key, {})
    return int(value.get("intValue", value.get("doubleValue", 0)))


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "gaia2-langchain"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        trace_dir = await environment.exec(f"mkdir -p {TRACES_DIR} && chmod 0777 {TRACES_DIR}", user="root")
        if trace_dir.return_code != 0:
            raise RuntimeError(f"Could not create trace directory: {trace_dir.stderr or trace_dir.stdout}")

        for entry in AGENT_DIR.iterdir():
            if entry.name in EXCLUDE or any(fnmatch.fnmatch(entry.name, pattern) for pattern in ("output.*", ".env.*")):
                continue
            if entry.is_file():
                await environment.upload_file(entry, f"/app/{entry.name}")
            elif entry.is_dir():
                await environment.upload_dir(entry, f"/app/{entry.name}")

        result = None
        for attempt in range(3):
            result = await environment.exec(
                "if [ -x /installed-agent/bin/uv ]; then "
                "cd /app && UV_HTTP_TIMEOUT=300 /installed-agent/bin/uv sync --project /app --frozen; "
                "else cd /app && UV_HTTP_TIMEOUT=300 uv sync --frozen; fi"
            )
            if result.return_code == 0:
                return
            logger.warning(
                "dependency install attempt %d failed: %s", attempt + 1, (result.stderr or result.stdout)[-500:]
            )
            if attempt < 2:
                await asyncio.sleep(10)
        if result is None:
            raise RuntimeError("GAIA2 LangChain dependency installation did not run")
        raise RuntimeError(f"Could not install GAIA2 LangChain dependencies: {result.stderr or result.stdout}")

    @staticmethod
    def _parse_trace_metrics(traces_dir: str) -> dict[str, int]:
        metrics = {"n_input_tokens": 0, "n_output_tokens": 0, "n_cache_tokens": 0}
        for path in glob.glob(f"{traces_dir}/**/*.jsonl", recursive=True):
            try:
                for line in Path(path).read_text().splitlines():
                    data = json.loads(line)
                    for resource in data.get("resourceSpans", []):
                        for scope in resource.get("scopeSpans", []):
                            for span in scope.get("spans", []):
                                attrs = {item["key"]: item["value"] for item in span.get("attributes", [])}
                                if attrs.get("openinference.span.kind", {}).get("stringValue") != "LLM":
                                    continue
                                metrics["n_input_tokens"] += _attribute_int(attrs, "llm.token_count.prompt")
                                metrics["n_output_tokens"] += _attribute_int(attrs, "llm.token_count.completion")
                                metrics["n_cache_tokens"] += _attribute_int(
                                    attrs, "llm.token_count.prompt_details.cache_read"
                                )
            except Exception:
                logger.debug("Unable to parse trace %s", path, exc_info=True)
        return metrics

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        env = {name: value for name in MODEL_ENV if (value := os.environ.get(name))}
        env.update(self.extra_env)
        for server in environment.task_env_config.mcp_servers:
            if server.name == "are" and server.url:
                env["ARE_MCP_URL"] = server.url
                break
        if self.model_name:
            env["AUT_MODEL_NAME"] = self.model_name

        command = (
            "if [ -x /installed-agent/bin/uv ]; then "
            "cd /app && /installed-agent/bin/uv run --project /app --frozen python main.py "
            f"--prompt {shlex.quote(instruction.strip())} --trace-path {TRACES_DIR}/trace.jsonl; "
            "else cd /app && uv run --frozen python main.py "
            f"--prompt {shlex.quote(instruction.strip())} --trace-path {TRACES_DIR}/trace.jsonl; fi"
        )
        result = await environment.exec(command, env=env)

        temporary_trace_dir = tempfile.mkdtemp(prefix="gaia2_langchain_traces_")
        try:
            await environment.download_dir(TRACES_DIR, temporary_trace_dir)
            metrics = self._parse_trace_metrics(temporary_trace_dir)
            context.n_input_tokens = metrics["n_input_tokens"]
            context.n_output_tokens = metrics["n_output_tokens"]
            context.n_cache_tokens = metrics["n_cache_tokens"]
        except Exception:
            logger.debug("No traces were available", exc_info=True)
        finally:
            shutil.rmtree(temporary_trace_dir, ignore_errors=True)

        context.metadata = {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.return_code}
        if result.return_code != 0:
            raise RuntimeError(f"GAIA2 LangChain agent failed: {result.stderr or result.stdout}")
