# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = []
# ///

"""Recreate local Dataspace Harbor tasks from immutable public sources."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
VERIFIER = ROOT / "verifier.py"
HF_REVISION = "96be19257d7aa251dbce4771d46a26fc36f6dc52"
ARCHIVE_URL = (
    f"https://huggingface.co/datasets/HKUSTDial/DataSpace/resolve/{HF_REVISION}/release/DataSpace-Benchmark.zip"
)
ARCHIVE_SHA256 = "68f221fafcf0b50396eca55f8298af1ad73d586a6cac6995916afca535a560af"
TASKS_URL = f"https://huggingface.co/datasets/HKUSTDial/DataSpace/resolve/{HF_REVISION}/data/tasks.jsonl"
TASKS_SHA256 = "2afa196004c19e4b0e04f1689762f6a224beecfe6f3b02f99c7e3e1d09fa1474"
UPSTREAM_REPOSITORY = "https://github.com/HKUSTDial/DataSpace.git"
UPSTREAM_COMMIT = "6491caa4c70cc06cacb6103ba73cefb00746abfe"
EVALUATOR_SHA256 = "9eeb1edcc72d963610f497ebf98287887659f52656092ada0a55290a066bfbc8"
EXPECTED_TASKS = 410
EXPECTED_PUBLIC_REFERENCES = 60
DEFAULT_BASE_IMAGE = "dataspace-workbench-agent:1.0"


class PreparationError(RuntimeError):
    """The pinned input or generated benchmark is unusable."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, expected: str) -> Path:
    if destination.is_file() and sha256(destination) == expected:
        print(f"[cache] {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    print(f"[fetch] {url}")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "nemo-experimentalist/dataspace"})
        with urllib.request.urlopen(request, timeout=600) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=4 * 1024 * 1024)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise PreparationError(f"Could not download {url}: {error}") from error
    actual = sha256(partial)
    if actual != expected:
        partial.unlink(missing_ok=True)
        raise PreparationError(f"Checksum mismatch for {url}: expected {expected}, got {actual}")
    os.replace(partial, destination)
    return destination


def run(command: Sequence[str], *, cwd: Path | None = None) -> None:
    print("[run]", " ".join(command))
    completed = subprocess.run(command, cwd=cwd, check=False)
    if completed.returncode:
        raise PreparationError(f"Command exited {completed.returncode}: {' '.join(command)}")


def checkout_upstream(cache: Path) -> Path:
    checkout = cache / f"DataSpace-{UPSTREAM_COMMIT}"
    if not (checkout / ".git").is_dir():
        if checkout.exists():
            shutil.rmtree(checkout)
        run(["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM_REPOSITORY, str(checkout)])
    run(["git", "fetch", "--depth=1", "origin", UPSTREAM_COMMIT], cwd=checkout)
    run(["git", "checkout", "--detach", UPSTREAM_COMMIT], cwd=checkout)
    actual = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=checkout, check=True, capture_output=True, text=True
    ).stdout.strip()
    if actual != UPSTREAM_COMMIT:
        raise PreparationError(f"Upstream checkout is {actual}, expected {UPSTREAM_COMMIT}")
    return checkout


def build_images(cache: Path) -> None:
    upstream = checkout_upstream(cache)
    run(
        [
            "docker",
            "build",
            "-t",
            "dataspace-workbench:1.0",
            "-f",
            "baseline/docker/Dockerfile.workbench",
            "baseline",
        ],
        cwd=upstream,
    )
    run(
        [
            "docker",
            "build",
            "-t",
            DEFAULT_BASE_IMAGE,
            "-f",
            str(ROOT / "Dockerfile.runtime"),
            str(ROOT / "baselines/nooa"),
        ],
        cwd=ROOT,
    )


def load_records(path: Path) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
                task_id = str(row["task_id"])
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise PreparationError(f"Invalid tasks.jsonl record {line_number}: {error}") from error
            if task_id in records:
                raise PreparationError(f"Duplicate source task ID {task_id}")
            records[task_id] = row
    if len(records) != EXPECTED_TASKS:
        raise PreparationError(f"Expected {EXPECTED_TASKS} source tasks, found {len(records)}")
    public = [task_id for task_id, row in records.items() if row.get("reference_available") is True]
    if len(public) != EXPECTED_PUBLIC_REFERENCES:
        raise PreparationError(f"Expected {EXPECTED_PUBLIC_REFERENCES} public references, found {len(public)}")
    return records


def selected_ids(records: dict[str, dict[str, object]], path: Path | None) -> list[str]:
    public = [task_id for task_id, row in records.items() if row.get("reference_available") is True]
    if path is None:
        return public
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PreparationError(f"Could not read {path}: {error}") from error
    if isinstance(payload, dict):
        payload = payload.get("task_ids", payload.get("tasks"))
    if not isinstance(payload, list):
        raise PreparationError("Task selection must be a JSON list or contain task_ids/tasks")
    result = list(dict.fromkeys(str(item.get("task_id") if isinstance(item, dict) else item) for item in payload))
    for task_id in result:
        if task_id not in records:
            raise PreparationError(f"Unknown task ID {task_id}")
        if records[task_id].get("reference_available") is not True:
            raise PreparationError(f"{task_id} has no public reference and cannot be scored locally")
    return result


def archive_root(archive: zipfile.ZipFile) -> PurePosixPath:
    roots = {PurePosixPath(name).parts[0] for name in archive.namelist() if name.strip("/")}
    if len(roots) != 1:
        raise PreparationError(f"Expected one archive root, found {sorted(roots)}")
    return PurePosixPath(roots.pop())


def safe_member(name: str, root: PurePosixPath) -> PurePosixPath:
    path = PurePosixPath(name)
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise PreparationError(f"Archive member escapes root: {name}") from error
    if relative.is_absolute() or ".." in relative.parts:
        raise PreparationError(f"Unsafe archive member: {name}")
    return relative


def extract(archive: zipfile.ZipFile, name: str, destination: Path, root: PurePosixPath) -> None:
    safe_member(name, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(name) as source, destination.open("wb") as output:
        shutil.copyfileobj(source, output)


def canonical_bundle(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.GNU_FORMAT) as bundle:
                for path in sorted(source.rglob("*")):
                    if not path.is_file():
                        continue
                    info = bundle.gettarinfo(str(path), arcname=str(path.relative_to(source)))
                    info.mtime = 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mode = 0o664
                    with path.open("rb") as handle:
                        bundle.addfile(info, handle)
    return sha256(destination)


def size_bucket(byte_count: object) -> str:
    size = int(byte_count)
    if size <= 10_000_000:
        return "small"
    if size <= 50_000_000:
        return "medium"
    return "large"


def language(question: str) -> str:
    return "zh" if any("\u4e00" <= character <= "\u9fff" for character in question) else "en"


def task_toml(task_id: str, record: dict[str, object]) -> str:
    modalities = record.get("modalities", [])
    has_video = isinstance(modalities, list) and "video" in modalities
    return f'''# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Generated by benchmarks/dataspace/prepare.py. Do not edit.

version = "1.0"

[task]
name = "dataspace/{task_id}"
authors = []
keywords = ["data-agent", "analytics", "multimodal"]

[metadata]
source_benchmark = "Dataspace"
source_task_id = "{task_id}"
source_revision = "{HF_REVISION}"
evaluator_commit = "{UPSTREAM_COMMIT}"
difficulty = "hard"
category = "data-analysis"
language = "{language(str(record.get("question", "")))}"
has_video = {str(has_video).lower()}
size_bucket = "{size_bucket(record.get("context_bytes", 0))}"

[verifier]
timeout_sec = 900.0
network_mode = "no-network"

[agent]
timeout_sec = 1800.0
env = {{ INFERENCE_API_KEY = "${{INFERENCE_API_KEY}}", INFERENCE_BASE_URL = "${{INFERENCE_BASE_URL}}", AUT_MODEL_NAME = "${{AUT_MODEL_NAME}}", LITELLM_LOCAL_MODEL_COST_MAP = "True" }}
network_mode = "allowlist"
allowed_hosts = []

[environment]
env = {{ INFERENCE_API_KEY = "${{INFERENCE_API_KEY}}", INFERENCE_BASE_URL = "${{INFERENCE_BASE_URL}}", AUT_MODEL_NAME = "${{AUT_MODEL_NAME}}" }}
build_timeout_sec = 1800.0
cpus = 2
memory_mb = 8192
storage_mb = 20480
gpus = 0
mcp_servers = []
network_mode = "public"

[verifier.env]
[solution.env]
'''


def instruction(question: str) -> str:
    return f"""{question.strip()}

## Workspace

The task data is under `/mnt/workspace`. It may contain CSV, JSON, SQLite,
Markdown, PDF, image, and video files. Discover and integrate the relevant evidence.
Generic utilities are documented at `/opt/dataspace/TOOLS.md`. Network access is disabled.

## Answer contract

Write exactly one rectangular UTF-8 CSV to `/mnt/output/prediction.csv`. Nothing else
is scored. Include every required row and no extras. Headers and column order are not
scored; row order matters only when the question implies it. Preserve numeric precision.
"""


def dockerfile(payload_digest: str, base_image: str) -> str:
    return f"""# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Generated by benchmarks/dataspace/prepare.py. Do not edit.
ARG BASE_IMAGE={base_image}
FROM ${{BASE_IMAGE}}
SHELL ["/bin/bash", "-c"]
ARG PAYLOAD_SHA256={payload_digest}
COPY workspace.tar.gz /tmp/workspace.tar.gz
RUN set -euo pipefail \\
 && mkdir -p /mnt/workspace /mnt/output \\
 && echo "$PAYLOAD_SHA256  /tmp/workspace.tar.gz" | sha256sum -c - \\
 && tar -xzf /tmp/workspace.tar.gz -C /mnt/workspace \\
 && rm /tmp/workspace.tar.gz \\
 && chmod 0777 /mnt/output
WORKDIR /app
"""


def test_script(task_id: str) -> str:
    return f"""#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -uo pipefail
mkdir -p /logs/verifier
python3 /tests/verifier.py --task-id {task_id}
status=$?
test -f /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt
exit $status
"""


def solve_script() -> str:
    return """#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Deliberately wrong plumbing check. A reward of 1 indicates a gold leak.
set -uo pipefail
leaked="$(find /mnt/workspace -maxdepth 3 \\( -name gold.csv -o -name 'task_*.json' \\) 2>/dev/null || true)"
test -z "$leaked" || { echo "GOLD-LEAK: $leaked" >&2; exit 1; }
mkdir -p /mnt/output
printf 'deliberately_wrong\nnemo-experimentalist-plumbing-check\n' > /mnt/output/prediction.csv
"""


def write_task(
    archive: zipfile.ZipFile,
    root: PurePosixPath,
    task_id: str,
    record: dict[str, object],
    evaluator: Path,
    destination: Path,
    base_image: str,
) -> str:
    context_prefix = f"{root}/input/{task_id}/context/"
    names = set(archive.namelist())
    context = sorted(name for name in names if name.startswith(context_prefix) and not name.endswith("/"))
    gold = f"{root}/output/{task_id}/gold.csv"
    config = f"{root}/evaluation/configs/{task_id}.json"
    if not context or gold not in names or config not in names:
        raise PreparationError(f"{task_id}: archive lacks context, gold, or frozen config")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{task_id}-", dir=destination.parent) as temporary:
        staged = Path(temporary)
        workspace = staged / ".workspace"
        for name in context:
            relative = PurePosixPath(name).relative_to(PurePosixPath(context_prefix))
            extract(archive, name, workspace / relative, root)
        payload = canonical_bundle(workspace, staged / "environment/workspace.tar.gz")
        shutil.rmtree(workspace)
        tests = staged / "tests"
        extract(archive, gold, tests / "gold.csv", root)
        extract(archive, config, tests / f"{task_id}.json", root)
        shutil.copyfile(evaluator, tests / "evaluate.py")
        shutil.copyfile(VERIFIER, tests / "verifier.py")
        (tests / "test.sh").write_text(test_script(task_id), encoding="utf-8")
        (tests / "test.sh").chmod(0o755)
        (staged / "solution").mkdir()
        (staged / "solution/solve.sh").write_text(solve_script(), encoding="utf-8")
        (staged / "solution/solve.sh").chmod(0o755)
        (staged / "task.toml").write_text(task_toml(task_id, record), encoding="utf-8")
        (staged / "instruction.md").write_text(instruction(str(record["question"])), encoding="utf-8")
        (staged / "environment/Dockerfile").write_text(dockerfile(payload, base_image), encoding="utf-8")
        if any(path.name == "gold.csv" for path in (staged / "environment").rglob("*")):
            raise PreparationError(f"{task_id}: gold leaked into the environment")
        shutil.move(staged, destination)
    return payload


def prepare(args: argparse.Namespace) -> dict[str, object]:
    cache: Path = args.cache_dir
    metadata = download(TASKS_URL, cache / "tasks.jsonl", TASKS_SHA256)
    records = load_records(metadata)
    requested = selected_ids(records, args.task_ids_file)
    evaluator = download(
        f"https://raw.githubusercontent.com/HKUSTDial/DataSpace/{UPSTREAM_COMMIT}/evaluation/evaluate.py",
        cache / "evaluate.py",
        EVALUATOR_SHA256,
    )
    archive_path = args.archive or cache / "DataSpace-Benchmark.zip"
    if args.archive:
        if not archive_path.is_file() or sha256(archive_path) != ARCHIVE_SHA256:
            raise PreparationError(f"--archive must match SHA-256 {ARCHIVE_SHA256}")
    else:
        download(ARCHIVE_URL, archive_path, ARCHIVE_SHA256)
    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payloads: dict[str, str] = {}
    with zipfile.ZipFile(archive_path) as archive:
        root = archive_root(archive)
        public_configs = {
            PurePosixPath(name).stem
            for name in archive.namelist()
            if name.startswith(f"{root}/evaluation/configs/") and name.endswith(".json")
        }
        expected_public = {task_id for task_id, row in records.items() if row.get("reference_available") is True}
        if public_configs != expected_public:
            raise PreparationError("Archive public-reference configs do not match tasks.jsonl")
        for index, task_id in enumerate(requested, start=1):
            destination = args.output_dir / task_id
            if destination.exists():
                if args.resume:
                    print(f"[{index}/{len(requested)}] existing {task_id}")
                    payloads[task_id] = sha256(destination / "environment/workspace.tar.gz")
                    continue
                raise PreparationError(f"Refusing to overwrite {destination}; use --resume or --clean")
            print(f"[{index}/{len(requested)}] generating {task_id}")
            payloads[task_id] = write_task(
                archive, root, task_id, records[task_id], evaluator, destination, args.base_image
            )
    manifest: dict[str, object] = {
        "schema_version": 1,
        "sources": {
            "hf_revision": HF_REVISION,
            "archive_sha256": ARCHIVE_SHA256,
            "tasks_sha256": TASKS_SHA256,
            "upstream_commit": UPSTREAM_COMMIT,
            "evaluator_sha256": EVALUATOR_SHA256,
        },
        "task_count": len(requested),
        "task_ids": requested,
        "payload_sha256": payloads,
    }
    (args.output_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--task-ids-file", type=Path)
    parser.add_argument("--base-image", default=DEFAULT_BASE_IMAGE)
    parser.add_argument("--build-images", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and args.clean:
        parser.error("--resume and --clean are mutually exclusive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.build_images:
            build_images(args.cache_dir)
        manifest = prepare(args)
    except (PreparationError, OSError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Prepared {manifest['task_count']} Dataspace tasks in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
