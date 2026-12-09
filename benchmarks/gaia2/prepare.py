# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "datasets==3.6.0",
#   "harbor==0.20.0",
# ]
# ///

"""Prepare local Harbor tasks from the pinned public GAIA2 sources."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

DATASET_REPOSITORY = "meta-agents-research-environments/gaia2"
DATASET_REVISION = "78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99"
FILESYSTEM_REPOSITORY = "meta-agents-research-environments/gaia2_filesystem"
FILESYSTEM_REVISION = "132e26376f5e963bb59f64bcccdd02188cb08dee"
HARBOR_REVISION = "562060466ac8b5e5b77fd0d591eeb16945909f68"
FASTMCP_VERSION = "4.1.4"
CONFIGURATIONS = ("execution", "search", "adaptability", "time", "ambiguity")
SOURCE_SPLIT = "validation"
EXPECTED_PER_CONFIGURATION = 160

HARBOR_TEMPLATE_ROOT = (
    f"https://raw.githubusercontent.com/harbor-framework/harbor/{HARBOR_REVISION}/adapters/gaia2/template"
)
HARBOR_FILES = {
    "instruction.md": ("instruction-cli.md", "ced6202d2ff89d3021a0a63bec38c91a6aec0058f4e6536afbe8bec6a6bf80af"),
    "task.toml": ("task-cli.toml", "44a007d0bc86b0ee35d198d68479c3d4004dab5ef4a381e6b4bb5526b7695083"),
    "environment/docker-compose.yaml": (
        "docker-compose-cli.yaml",
        "93a7e4ae39f8cc3e50e7296e542e9bb88adaa9d9b17a6087a59976c4caf15ac8",
    ),
    "environment/are-sidecar/Dockerfile": (
        "environment/are-sidecar/Dockerfile",
        "6d2e095d2aa44cc3be420ea0bec65d6f524450e30cfa3c0fdd7b340c4fc4e829",
    ),
    "environment/are-sidecar/are_mcp_server.py": (
        "environment/are-sidecar/are_mcp_server.py",
        "9c4f9b256d8315debd5a0a42f86e5ba31e2d745c46efe5fa062da76f69e179d0",
    ),
    "tests/test.sh": ("tests/test-cli.sh", "d2e6ba1b461ad7ce59e4d1438f5161c76a1ab10f0c4e2803fe5c12f2be24aeef"),
    "tests/llm_judge.py": (
        "tests/llm_judge.py",
        "b509871b58350c6fef35ab00aa019903d4baa8580e8c11db27dd2fc4fbfb46da",
    ),
}

MAIN_DOCKERFILE = """FROM python:3.12-slim-bookworm
WORKDIR /app
RUN apt-get update \\
    && apt-get install -y --no-install-recommends curl git \\
    && rm -rf /var/lib/apt/lists/* \\
    && pip install --no-cache-dir uv==0.9.24
"""


class PreparationError(RuntimeError):
    """A pinned input or generated task failed validation."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_harbor_files(cache_dir: Path) -> dict[str, str]:
    """Download the pinned adapter files and reject any unexpected content."""
    rendered: dict[str, str] = {}
    for destination, (source, expected) in HARBOR_FILES.items():
        cached = cache_dir / source
        if cached.is_file():
            payload = cached.read_bytes()
            if sha256(payload) == expected:
                rendered[destination] = payload.decode("utf-8")
                continue
        cached.parent.mkdir(parents=True, exist_ok=True)
        partial = cached.with_suffix(cached.suffix + ".partial")
        partial.unlink(missing_ok=True)
        try:
            with urllib.request.urlopen(f"{HARBOR_TEMPLATE_ROOT}/{source}", timeout=120) as response:
                payload = response.read()
            partial.write_bytes(payload)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise PreparationError(f"Could not download Harbor template {source}: {exc}") from exc
        actual = sha256(payload)
        if actual != expected:
            partial.unlink(missing_ok=True)
            raise PreparationError(f"Checksum mismatch for Harbor template {source}: {actual}")
        partial.replace(cached)
        rendered[destination] = payload.decode("utf-8")
    return rendered


def task_id(configuration: str, source_id: str) -> str:
    return f"gaia2-{configuration}-{source_id.lower()}"


def metadata(record: Mapping[str, Any], configuration: str) -> dict[str, Any]:
    scenario = json.loads(str(record["data"]))
    events = scenario.get("events", []) or []
    definition = scenario.get("metadata", {}).get("definition", {})
    event_count = len(events)
    difficulty = "easy" if event_count <= 4 else "medium" if event_count <= 10 else "hard"
    category = str(record.get("category") or configuration).lower()
    tags = ["gaia2", SOURCE_SPLIT, configuration, category, difficulty, "official"]
    tags.extend(str(tag).lower().replace(" ", "-") for tag in definition.get("tags", []) if str(tag))
    functions = Counter(str((event.get("action") or {}).get("function") or "") for event in events)
    return {
        "source_id": str(record["id"]),
        "scenario_id": str(record["scenario_id"]),
        "config": configuration,
        "category": category,
        "difficulty": difficulty,
        "event_count": event_count,
        "tags": list(dict.fromkeys(tags)),
        "app_names": [str(app.get("name") or app.get("class_name") or "unknown") for app in scenario.get("apps", [])],
        "top_action_functions": [name for name, _ in functions.most_common(12) if name],
        "scenario_json": json.dumps(scenario, ensure_ascii=False, indent=2) + "\n",
    }


def oracle_artifacts(scenario_json: str) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    answer: str | None = None
    messages: list[str] = []
    actions: list[dict[str, Any]] = []
    for event in json.loads(scenario_json).get("events", []):
        action = event.get("action") or {}
        args = {
            str(argument["name"]): argument.get("value")
            for argument in action.get("args", [])
            if isinstance(argument, dict) and "name" in argument
        }
        content = str(args.get("content", "")).strip()
        if event.get("event_type") == "USER" and content:
            messages.append(content)
        function = str(action.get("function", "")).strip()
        if event.get("event_type") == "AGENT" and function:
            if function == "send_message_to_user" and content:
                answer = content
            actions.append(
                {
                    "event_id": event.get("event_id", event.get("id")),
                    "event_type": event.get("event_type"),
                    "event_time": event.get("event_time"),
                    "parent_event_ids": event.get("parent_event_ids", []),
                    "function": function,
                    "app": action.get("app", ""),
                    "args": args,
                }
            )
    task = "\n\n".join(f"User message {index + 1}:\n{message}" for index, message in enumerate(messages)) or None
    return answer, task, actions


def deterministic_gzip(content: bytes) -> bytes:
    """Produce the same gzip stream on Python 3.12 and 3.13."""
    payload = bytearray(gzip.compress(content, compresslevel=9, mtime=0))
    payload[9] = 3  # Normalize the gzip OS field to Unix.
    return bytes(payload)


def render(content: str, item: Mapping[str, Any]) -> str:
    values = {
        "SOURCE_ID": item["source_id"],
        "SCENARIO_ID": item["scenario_id"],
        "CONFIG": item["config"],
        "SPLIT": SOURCE_SPLIT,
        "CATEGORY": item["category"],
        "DIFFICULTY": item["difficulty"],
        "EVENT_COUNT": str(item["event_count"]),
        "SCENARIO_SIZE_CHARS": str(len(item["scenario_json"])),
        "TAGS_JSON": json.dumps(item["tags"]),
        "APP_NAMES_JSON": json.dumps(item["app_names"]),
        "TOP_ACTION_APPS_JSON": "[]",
        "TOP_ACTION_FUNCTIONS_JSON": json.dumps(item["top_action_functions"]),
    }
    for key, value in values.items():
        content = content.replace(f"__{key}__", str(value))
    return content


def adapt_harbor_file(relative: str, content: str) -> str:
    """Apply the local credential, isolation, and pinned-source contract."""
    if relative == "task.toml":
        content = content.replace('name = "gaia2-cli/', 'name = "gaia2/')
        content = content.replace(
            'network_mode = "public"\ntimeout_sec = 2400.0',
            'network_mode = "allowlist"\nallowed_hosts = []\ntimeout_sec = 2400.0',
        )
        content = content.replace('OPENAI_API_KEY = "${OPENAI_API_KEY}"', 'OPENAI_API_KEY = "${INFERENCE_API_KEY}"')
        content = content.replace(
            'OPENAI_BASE_URL = "${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"',
            'OPENAI_BASE_URL = "${INFERENCE_BASE_URL}"',
        )
        content = content.replace(
            'JUDGE_MODEL = "${JUDGE_MODEL:-openai/gpt-4o-mini}"', 'JUDGE_MODEL = "${JUDGE_MODEL}"'
        )
        content = content.replace('url = "http://are-sidecar:8000/mcp"', 'url = "http://localhost:8000/mcp/"')
        environment_marker = "gpus = 0\n"
        if environment_marker not in content:
            raise PreparationError("Harbor task template has no expected environment GPU setting")
        content = content.replace(
            environment_marker,
            environment_marker
            + 'env = { INFERENCE_API_KEY = "${INFERENCE_API_KEY}", '
            + 'INFERENCE_BASE_URL = "${INFERENCE_BASE_URL}" }\n',
            1,
        )
    elif relative == "environment/docker-compose.yaml":
        content = content.replace("scenario.json", "scenario.json.gz")
        lines = content.splitlines(keepends=True)
        filtered: list[str] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if stripped.rstrip("\r\n").split("#", 1)[0].rstrip() in {"expose:", "ports:"}:
                index += 1
                while index < len(lines):
                    nested = lines[index]
                    nested_stripped = nested.lstrip()
                    nested_indent = len(nested) - len(nested_stripped)
                    if nested_stripped.strip() and nested_indent <= indent:
                        break
                    index += 1
                continue
            filtered.append(line)
            index += 1
        content = "".join(filtered)
    elif relative == "environment/are-sidecar/Dockerfile":
        # Keep the template's standalone FastMCP server, pinned. The SDK's bundled
        # mcp.server.fastmcp emits string-typed tool parameters without
        # additionalProperties, which roughly halved the LangChain baseline.
        fastmcp = "RUN pip install --no-cache-dir fastmcp\n"
        if fastmcp not in content:
            raise PreparationError("Harbor sidecar Dockerfile has no expected FastMCP install")
        content = content.replace(fastmcp, f"RUN pip install --no-cache-dir fastmcp=={FASTMCP_VERSION}\n", 1)
        needle = '    repo_type="dataset",\n'
        if needle not in content:
            raise PreparationError("Harbor sidecar Dockerfile has no expected snapshot_download call")
        content = content.replace(needle, f'{needle}    revision="{FILESYSTEM_REVISION}",\n', 1)
        sidecar_copy = "COPY are_mcp_server.py ."
        if sidecar_copy not in content:
            raise PreparationError("Harbor sidecar Dockerfile has no expected server COPY")
        content = content.replace(sidecar_copy, "COPY are_mcp_server.py gaia2_runtime.py ./", 1)
    elif relative == "environment/are-sidecar/are_mcp_server.py":
        environment_import = "from are.simulation.environment import Environment, EnvironmentConfig, EnvironmentType"
        if environment_import not in content:
            raise PreparationError("Harbor sidecar server has no expected environment import")
        content = content.replace(
            environment_import,
            "from are.simulation.environment import EnvironmentConfig, EnvironmentType\n"
            "from gaia2_runtime import ManualClockEnvironment as Environment, initialize_scenario",
            1,
        )
        initialization = "scenario.initialize()"
        if initialization not in content:
            raise PreparationError("Harbor sidecar server has no expected scenario initialization")
        content = content.replace(initialization, "initialize_scenario(scenario)", 1)
        content = content.replace(
            "from dataclasses import asdict, is_dataclass\n",
            "from dataclasses import asdict, is_dataclass\nimport gzip\n",
            1,
        )
        needle = "scenario_json = SCENARIO_PATH.read_text()"
        if needle not in content:
            raise PreparationError("Harbor sidecar server has no expected scenario loader")
        content = content.replace(
            needle, 'scenario_json = gzip.open(SCENARIO_PATH, mode="rt", encoding="utf-8").read()', 1
        )
    return content


def write_task(destination: Path, item: Mapping[str, Any], templates: Mapping[str, str]) -> None:
    if destination.exists():
        raise PreparationError(f"Refusing to overwrite {destination}; pass --resume to retain it")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        staged = Path(temporary)
        for relative, template in templates.items():
            path = staged / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(adapt_harbor_file(relative, render(template, item)), encoding="utf-8")
        environment = staged / "environment"
        shutil.copyfile(
            Path(__file__).with_name("sidecar_runtime.py"), environment / "are-sidecar" / "gaia2_runtime.py"
        )
        (environment / "Dockerfile").write_text(MAIN_DOCKERFILE, encoding="utf-8")
        (environment / "scenario.json.gz").write_bytes(deterministic_gzip(str(item["scenario_json"]).encode("utf-8")))
        answer, task, actions = oracle_artifacts(str(item["scenario_json"]))
        tests = staged / "tests"
        (tests / "oracle_events.json").write_text(
            json.dumps(actions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (tests / "oracle_answer.txt").write_text((answer or "") + "\n", encoding="utf-8")
        if task:
            (tests / "oracle_task.txt").write_text(task + "\n", encoding="utf-8")
        (tests / "test.sh").chmod(0o755)
        public_metadata = {key: value for key, value in item.items() if key != "scenario_json"}
        (staged / "task_metadata.json").write_text(json.dumps(public_metadata, indent=2) + "\n", encoding="utf-8")
        shutil.move(staged, destination)


def records(configuration: str) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset  # Imported only by the networked preparation command.

    return load_dataset(
        DATASET_REPOSITORY,
        name=configuration,
        split=SOURCE_SPLIT,
        revision=DATASET_REVISION,
    )


def requested_ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    return set(value.get("task_ids", [])) if isinstance(value, dict) else set(value)


def prepare(output_dir: Path, cache_dir: Path, selected: set[str] | None, resume: bool) -> tuple[int, int]:
    templates = fetch_harbor_files(cache_dir / "harbor")
    written = reused = 0
    seen: set[str] = set()
    for configuration in CONFIGURATIONS:
        source_records = list(records(configuration))
        if len(source_records) != EXPECTED_PER_CONFIGURATION:
            raise PreparationError(
                f"{configuration}: expected {EXPECTED_PER_CONFIGURATION} records, got {len(source_records)}"
            )
        for record in source_records:
            item = metadata(record, configuration)
            identifier = task_id(configuration, item["source_id"])
            if identifier in seen:
                raise PreparationError(f"Duplicate task id: {identifier}")
            seen.add(identifier)
            if selected is not None and identifier not in selected:
                continue
            destination = output_dir / identifier
            if destination.exists() and resume:
                runtime = destination / "environment/are-sidecar/gaia2_runtime.py"
                if (
                    not runtime.is_file()
                    or runtime.read_bytes() != Path(__file__).with_name("sidecar_runtime.py").read_bytes()
                ):
                    raise PreparationError(
                        f"Task {identifier} has an outdated GAIA2 sidecar; prepare into a new output directory"
                    )
                reused += 1
                continue
            write_task(destination, item, templates)
            written += 1
    if len(seen) != len(CONFIGURATIONS) * EXPECTED_PER_CONFIGURATION:
        raise PreparationError(f"Expected 800 unique source tasks, got {len(seen)}")
    if selected is not None and written + reused != len(selected):
        missing = sorted(selected - seen)
        raise PreparationError(f"Requested task IDs were not found: {missing[:5]}")
    return written, reused


def main() -> None:
    benchmark = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=benchmark / "datasets")
    parser.add_argument("--cache-dir", type=Path, default=benchmark / ".cache")
    parser.add_argument("--task-ids-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before preparing it.")
    args = parser.parse_args()
    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    written, reused = prepare(args.output_dir, args.cache_dir, requested_ids(args.task_ids_file), args.resume)
    print(f"Prepared {written} and reused {reused} GAIA2 tasks in {args.output_dir}")


if __name__ == "__main__":
    main()
