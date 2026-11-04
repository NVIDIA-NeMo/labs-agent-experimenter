# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import fnmatch
import glob
import json
import logging
import shlex
import shutil
import tempfile
from pathlib import Path

from harbor import AgentContext, BaseAgent, BaseEnvironment

logger = logging.getLogger(__name__)

AGENT_DIR = Path(__file__).parent
ARTIFACTS_DIR = "/app/artifacts"
TRACES_DIR = "/workspace/traces"
COLLECTED_ARTIFACTS_DIR = "/logs/artifacts"
INSTALL_ATTEMPTS = 3

EXCLUDE = {
    "__pycache__",
    ".git",
    ".uv",
    ".venv",
    ".env",
    "traces",
    "artifacts",
}
EXCLUDE_GLOB = {"output.*", ".env.*"}


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "tau-banking-nooa"

    def version(self) -> str | None:
        return "2.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Upload this developer-owned agent and install its locked environment."""
        trace_dir = await environment.exec(f"mkdir -p {TRACES_DIR} && chmod 0777 {TRACES_DIR}", user="root")
        if trace_dir.return_code != 0:
            raise RuntimeError(f"Could not create trace directory: {trace_dir.stderr or trace_dir.stdout}")

        for entry in AGENT_DIR.iterdir():
            name = entry.name
            if name in EXCLUDE or any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDE_GLOB):
                continue
            if entry.is_file():
                await environment.upload_file(entry, f"/app/{name}")
            elif entry.is_dir():
                await environment.upload_dir(entry, f"/app/{name}")

        proc = None
        for attempt in range(1, INSTALL_ATTEMPTS + 1):
            proc = await environment.exec("cd /app && GIT_LFS_SKIP_SMUDGE=1 UV_HTTP_TIMEOUT=300 uv sync --frozen")
            if proc.return_code == 0:
                logger.info("[setup] %s", proc.stdout)
                return
            logger.warning(
                "[setup] install attempt %s/%s failed (rc=%s): stdout=%s stderr=%s",
                attempt,
                INSTALL_ATTEMPTS,
                proc.return_code,
                (proc.stdout or "")[-500:],
                (proc.stderr or "")[-500:],
            )
            if attempt < INSTALL_ATTEMPTS:
                await asyncio.sleep(10)
        assert proc is not None
        raise RuntimeError(
            f"Installation failed after {INSTALL_ATTEMPTS} attempts. "
            f"Last error (rc={proc.return_code}): {proc.stderr or proc.stdout}"
        )

    @staticmethod
    def _parse_trace_metrics(traces_dir: str) -> dict[str, int]:
        def token_count(attributes: dict[str, dict[str, object]], key: str) -> int:
            value = attributes.get(key, {})
            raw_count = value.get("intValue", value.get("doubleValue", 0))
            if not isinstance(raw_count, int | float | str):
                raise TypeError(f"Invalid token count for {key}: {raw_count!r}")
            return int(raw_count)

        n_input = n_output = n_cache = 0
        paths = glob.glob(f"{traces_dir}/**/*.jsonl", recursive=True)
        if not paths:
            raise FileNotFoundError(f"No JSONL traces found under {traces_dir}")

        for path in paths:
            with open(path, encoding="utf-8") as trace_file:
                for line_number, line in enumerate(trace_file, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        for resource_spans in data.get("resourceSpans", []):
                            for scope_spans in resource_spans.get("scopeSpans", []):
                                for span in scope_spans.get("spans", []):
                                    attributes = {
                                        attribute["key"]: attribute["value"] for attribute in span.get("attributes", [])
                                    }
                                    if attributes.get("openinference.span.kind", {}).get("stringValue") != "LLM":
                                        continue
                                    n_input += token_count(attributes, "llm.token_count.prompt")
                                    n_output += token_count(attributes, "llm.token_count.completion")
                                    n_cache += token_count(attributes, "llm.token_count.prompt_details.cache_read")
                    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        raise ValueError(f"Invalid trace data in {path}:{line_number}: {exc}") from exc
        return {"n_input_tokens": n_input, "n_output_tokens": n_output, "n_cache_tokens": n_cache}

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        env = dict(self.extra_env)
        for server in environment.task_env_config.mcp_servers:
            if server.name == "tau3-runtime" and server.url:
                env["TAU3_RUNTIME_URL"] = server.url
                break
        if self.model_name:
            env["AUT_MODEL_NAME"] = self.model_name

        proc = await environment.exec(
            f"cd /app && uv run --frozen python main.py --prompt {shlex.quote(instruction.strip())}",
            env=env,
        )

        temporary_traces = tempfile.mkdtemp(prefix="agent_traces_")
        metrics_error = None
        try:
            await environment.download_dir(TRACES_DIR, temporary_traces)
            metrics = self._parse_trace_metrics(temporary_traces)
            context.n_input_tokens = metrics["n_input_tokens"]
            context.n_output_tokens = metrics["n_output_tokens"]
            context.n_cache_tokens = metrics["n_cache_tokens"]
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            metrics_error = f"Trace metrics unavailable: {type(exc).__name__}: {exc}"
            logger.warning(metrics_error)
        finally:
            shutil.rmtree(temporary_traces, ignore_errors=True)

        await environment.exec(f"sh -c 'cp -r {ARTIFACTS_DIR}/* {COLLECTED_ARTIFACTS_DIR}/ 2>/dev/null || true'")
        context.metadata = {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.return_code,
            "metrics_error": metrics_error,
        }
        if proc.return_code != 0:
            raise RuntimeError(f"Agent process failed with exit code {proc.return_code}: {proc.stderr or proc.stdout}")
