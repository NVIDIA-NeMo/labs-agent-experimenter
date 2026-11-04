# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor adapter for the DABstep NOOA integration fixture."""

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
EXCLUDE_GLOB = {"output.*"}


def _attribute_int(attributes: dict, key: str) -> int:
    value = attributes.get(key, {})
    return int(value.get("intValue", value.get("doubleValue", 0)))


class WrappedAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "coder-repair-e2e"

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

        # Root creates the canonical trace directory once; the install stays on the
        # default user so /app does not end up root-owned under the agent.
        await environment.exec(f"mkdir -p {TRACES_DIR} && chmod 0777 {TRACES_DIR}", user="root")
        process = None
        for attempt in range(3):
            process = await environment.exec(
                "cd /app && python3 -m pip install --break-system-packages "
                "--disable-pip-version-check --no-cache-dir . && python3 -c 'import nooa'",
            )
            if process.return_code == 0:
                break
            output = process.stderr or process.stdout or ""
            logger.warning("pip install attempt %d failed: %s", attempt + 1, output[-500:])
            if attempt < 2:
                await asyncio.sleep(10)
        if process is None or process.return_code != 0:
            raise RuntimeError(f"pip install failed: {process.stderr or process.stdout}")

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
        with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as prompt_file:
            prompt_file.write(instruction)
            prompt_path = Path(prompt_file.name)
        try:
            await environment.upload_file(prompt_path, "/app/instruction.md")
        finally:
            prompt_path.unlink(missing_ok=True)

        process = await environment.exec(
            "mkdir -p /workspace/traces && cd /app && "
            "INFERENCE_API_KEY=${INFERENCE_API_KEY:-} "
            "INFERENCE_BASE_URL=${INFERENCE_BASE_URL:?INFERENCE_BASE_URL is required} "
            "python3 -m main --prompt-file /app/instruction.md --trace-path /workspace/traces/trace.jsonl"
        )
        temporary_directory = tempfile.mkdtemp(prefix="dabstep_traces_")
        try:
            await environment.download_dir(TRACES_DIR, temporary_directory)
            metrics = self._parse_trace_metrics(temporary_directory)
            context.n_input_tokens = metrics["n_input_tokens"]
            context.n_output_tokens = metrics["n_output_tokens"]
            context.n_cache_tokens = metrics["n_cache_tokens"]
        except Exception:
            logger.debug("No traces were available", exc_info=True)
        finally:
            shutil.rmtree(temporary_directory, ignore_errors=True)
        await environment.exec(f"sh -c 'cp -r {ARTIFACTS_DIR}/* {COLLECTED_ARTIFACTS_DIR}/ 2>/dev/null || true'")
        context.metadata = {
            "stdout": process.stdout,
            "stderr": process.stderr,
            "returncode": process.return_code,
        }
