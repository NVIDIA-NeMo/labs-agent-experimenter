# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize DABstep Harbor tasks from immutable public sources."""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

from huggingface_hub import hf_hub_download

HARBOR_REVISION = "7b8511ba7efb81c3b8b961ade38ec4429cf706f1"
OFFICIAL_REVISION = "297f1104cae47e36d2c14d5d1ad10dd123a7cc2c"
DEV_SHA256 = "aa5566125718bc1e827c312e72e885bb8d0050a50c7b9aaf66c50a70e2e92a63"
ROOT = Path(__file__).resolve().parent
PREAMBLE = """<environment>
You are working directly in the task container. Use local shell and file-editing tools to inspect the shared financial dataset and documentation under `/workdir/data/`. Do not modify files under `/tests` or run the verifier. Your only required deliverable is `/workdir/answer.txt`; write the final answer there exactly as requested, with no additional explanation.
</environment>

"""


def prepare(source: Path, development_tasks: Path, license_path: Path, destination: Path) -> None:
    """Publish all 454 tasks atomically, retaining upstream grading payloads.

    Args:
        source: Pinned Harbor snapshot downloaded from Hugging Face.
        development_tasks: Official, pinned development JSONL.
        license_path: Official source's license file.
        destination: New dataset directory; existing directories are rejected.
    """
    if destination.exists():
        raise FileExistsError(f"Dataset already exists: {destination}")
    if hashlib.sha256(development_tasks.read_bytes()).hexdigest() != DEV_SHA256:
        raise ValueError("Development task digest does not match the pinned source")
    folders = sorted((path for path in source.iterdir() if path.name.isdecimal()), key=lambda path: int(path.name))
    if len(folders) != 450:
        raise ValueError(f"Expected 450 Harbor tasks, found {len(folders)}")
    development = {row["task_id"]: row for row in map(json.loads, development_tasks.read_text().splitlines())}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        dataset = Path(temporary) / "datasets"
        dataset.mkdir()
        for folder in folders:
            shutil.copytree(folder, dataset / f"dabstep-{int(folder.name):04d}")
        for task_id, row in development.items():
            task = dataset / f"dabstep-{int(task_id):04d}"
            if not task.exists():
                shutil.copytree(source / "5", task)
            prompt = (source / "5/instruction.md").read_text()
            question_marker = "Here is the question you need to answer: "
            guidelines_marker = "\n\nHere are the guidelines you MUST follow when answering the question above: "
            suffix_marker = "\n\nBefore answering the question,"
            prefix, remainder = prompt.split(question_marker)
            _, remainder = remainder.split(guidelines_marker)
            _, suffix = remainder.split(suffix_marker)
            prompt = (
                prefix
                + question_marker
                + row["question"]
                + guidelines_marker
                + row["guidelines"]
                + suffix_marker
                + suffix
            )
            (task / "instruction.md").write_text(prompt)
            for relative in ("tests/test.sh", "solution/solve.sh"):
                path = task / relative
                path.write_text(
                    re.sub(
                        r"(<<'ANSWER_EOF'[^\n]*\n).*?(\nANSWER_EOF)",
                        lambda match: match[1] + row["answer"] + match[2],
                        path.read_text(),
                        flags=re.DOTALL,
                    )
                )
        template = (ROOT / "task-template/task.toml.template").read_text()
        for task in sorted(dataset.iterdir()):
            task_id = str(int(task.name.removeprefix("dabstep-")))
            metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]
            difficulty = development[task_id]["level"] if task_id in development else metadata["difficulty"]
            config = template.replace("@@NUMBER@@", task_id).replace("@@TASK_ID@@", task.name)
            config = config.replace("@@DIFFICULTY@@", difficulty).replace(
                "@@LEVEL@@", "1" if difficulty == "easy" else "4"
            )
            (task / "task.toml").write_text(config)
            prompt_path = task / "instruction.md"
            prompt_path.write_text(PREAMBLE + prompt_path.read_text())
            shutil.copyfile(ROOT / "task-template/environment/Dockerfile", task / "environment/Dockerfile")
            for relative in ("tests/test.sh", "solution/solve.sh"):
                (task / relative).chmod(0o755)
        shutil.copyfile(license_path, dataset / "UPSTREAM-LICENSE.txt")
        shutil.copyfile(source / "README.md", dataset / "UPSTREAM-README.md")
        dataset.rename(destination)


def main() -> None:
    """Download pinned sources and prepare the ignored local dataset."""
    files = [
        Path(hf_hub_download("adyen/DABstep", filename, repo_type="dataset", revision=OFFICIAL_REVISION))
        for filename in ("data/tasks/dev.jsonl", "LICENSE")
    ]
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) / "source"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--no-checkout",
                "https://huggingface.co/datasets/AdithyaSK/dabstep-harbor",
                str(source),
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(source), "checkout", "--quiet", HARBOR_REVISION], check=True)
        prepare(source, files[0], files[1], ROOT / "datasets")


if __name__ == "__main__":
    main()
