# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor adapter for the repository-owned DABStep LangChain baseline."""

import asyncio
import fnmatch
import glob
import json
import logging
import shutil
import tempfile
from pathlib import Path

from harbor import AgentContext, BaseAgent, BaseEnvironment

logger = logging.getLogger(__name__)
AGENT_DIR = Path(__file__).parent
ARTIFACTS_DIR = "/app/artifacts"
TRACES_DIR = "/workspace/traces"
COLLECTED_ARTIFACTS_DIR = "/logs/artifacts"
EXCLUDE = {"__pycache__", ".git", ".uv", ".venv", ".env", "traces", "artifacts"}
EXCLUDE_GLOB = {"output.*", ".env.*"}


def _attribute_int(attributes: dict, key: str) -> int:
    value = attributes.get(key, {})
    return int(value.get("intValue", value.get("doubleValue", 0)))


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "dabstep-langchain"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        for entry in AGENT_DIR.iterdir():
            if entry.name in EXCLUDE or any(fnmatch.fnmatch(entry.name, pattern) for pattern in EXCLUDE_GLOB):
                continue
            if entry.is_file():
                await environment.upload_file(entry, f"/app/{entry.name}")
            elif entry.is_dir():
                await environment.upload_dir(entry, f"/app/{entry.name}")

        proc = None
        for attempt in range(3):
            proc = await environment.exec(
                "cd /app && UV_HTTP_TIMEOUT=300 uv sync --frozen && "
                "uv run --frozen python -c 'import langchain, langchain_openai'"
            )
            if proc.return_code == 0:
                break
            logger.warning("Dependency install attempt %d failed: %s", attempt + 1, (proc.stderr or proc.stdout)[-500:])
            if attempt < 2:
                await asyncio.sleep(10)
        if proc is None or proc.return_code != 0:
            raise RuntimeError(f"Dependency installation failed: {proc.stderr or proc.stdout}")

    @staticmethod
    def _parse_trace_metrics(traces_dir: str) -> dict[str, int]:
        metrics = {"n_input_tokens": 0, "n_output_tokens": 0, "n_cache_tokens": 0}
        paths = glob.glob(f"{traces_dir}/**/*.jsonl", recursive=True)
        if not paths:
            raise ValueError("No JSONL trace files were collected")
        span_count = 0
        for path in paths:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    data = json.loads(line)
                    for resource in data.get("resourceSpans", []):
                        for scope in resource.get("scopeSpans", []):
                            for span in scope.get("spans", []):
                                span_count += 1
                                attrs = {item["key"]: item["value"] for item in span.get("attributes", [])}
                                if attrs.get("openinference.span.kind", {}).get("stringValue") != "LLM":
                                    continue
                                metrics["n_input_tokens"] += _attribute_int(attrs, "llm.token_count.prompt")
                                metrics["n_output_tokens"] += _attribute_int(attrs, "llm.token_count.completion")
                                metrics["n_cache_tokens"] += _attribute_int(
                                    attrs, "llm.token_count.prompt_details.cache_read"
                                )
        if not span_count:
            raise ValueError("Collected traces contain no spans")
        return metrics

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        env = dict(self.extra_env)
        if self.model_name:
            env["AUT_MODEL_NAME"] = self.model_name
        with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as prompt_file:
            prompt_file.write(instruction)
            prompt_path = Path(prompt_file.name)
        try:
            await environment.upload_file(prompt_path, "/app/instruction.md")
        finally:
            prompt_path.unlink(missing_ok=True)

        # A keyless local endpoint is valid, but there is no default endpoint: a missing
        # INFERENCE_BASE_URL stops the shell before the agent starts, and its message
        # reaches the RuntimeError below through stderr.
        proc = await environment.exec(
            "mkdir -p /app/traces && cd /app && "
            "INFERENCE_API_KEY=${INFERENCE_API_KEY:-} "
            "INFERENCE_BASE_URL=${INFERENCE_BASE_URL:?INFERENCE_BASE_URL is required} "
            "uv run --frozen python -m main "
            "--prompt-file /app/instruction.md --trace-path /workspace/traces/trace.jsonl",
            env=env,
        )
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "stdout.txt").write_text(proc.stdout or "")
        (self.logs_dir / "stderr.txt").write_text(proc.stderr or "")
        tmp_dir = tempfile.mkdtemp(prefix="dabstep_traces_")
        trace_error: Exception | None = None
        trace_error_message: str | None = None
        try:
            await environment.download_dir(TRACES_DIR, tmp_dir)
            metrics = self._parse_trace_metrics(tmp_dir)
            context.n_input_tokens = metrics["n_input_tokens"]
            context.n_output_tokens = metrics["n_output_tokens"]
            context.n_cache_tokens = metrics["n_cache_tokens"]
        except Exception as error:
            trace_error = error
            trace_error_message = f"Trace collection failed: {type(error).__name__}: {error}"
            logger.error(trace_error_message)
            (self.logs_dir / "trace-error.txt").write_text(trace_error_message + "\n")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        await environment.exec(f"cp -r {TRACES_DIR} {COLLECTED_ARTIFACTS_DIR}/traces 2>/dev/null || true")
        await environment.exec(f"sh -c 'cp -r {ARTIFACTS_DIR}/* {COLLECTED_ARTIFACTS_DIR}/ 2>/dev/null || true'")
        context.metadata = {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.return_code,
            "trace_error": trace_error_message,
        }
        if proc.return_code != 0:
            raise RuntimeError(f"DABStep LangChain agent failed: {proc.stderr or proc.stdout}")
        if trace_error is not None:
            raise RuntimeError(
                "DABStep trace collection failed; see trace-error.txt and agent metadata"
            ) from trace_error
