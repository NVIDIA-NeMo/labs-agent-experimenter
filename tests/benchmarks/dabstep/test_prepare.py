# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation preserves payloads and publishes a complete local corpus."""

import hashlib
import json
import runpy
import tomllib
from pathlib import Path

import pytest

from benchmarks.dabstep import prepare


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, Path]:
    source = tmp_path / "source"
    for number in range(1, 451):
        task = source / str(number)
        for folder in ("environment", "tests", "solution"):
            (task / folder).mkdir(parents=True)
        (task / "task.toml").write_text('[metadata]\ndifficulty = "easy"\n')
        (task / "instruction.md").write_text(
            "Here is the question you need to answer: Question five.\n\nHere are the guidelines you MUST follow when answering the question above: Guidelines five.\n\nBefore answering the question, read the manual.\n"
        )
        (task / "environment/Dockerfile").write_text("FROM upstream:mutable\n")
        (task / "tests/scorer.py").write_text("# Synthetic scorer fixture\n")
        for relative in ("tests/test.sh", "solution/solve.sh"):
            (task / relative).write_text("#!/bin/bash\ncat <<'ANSWER_EOF'\nNL\nANSWER_EOF\n")
    (source / "README.md").write_text("Synthetic upstream attribution\n")
    development = tmp_path / "dev.jsonl"
    rows = [
        {
            "task_id": "5",
            "question": "Question five.",
            "guidelines": "Guidelines five.",
            "answer": "NL",
            "level": "easy",
        }
    ] + [
        {
            "task_id": task_id,
            "question": f"Question {task_id}.",
            "guidelines": "New guidelines.",
            "answer": "A\\B\nC",
            "level": "hard",
        }
        for task_id in ("1273", "1464", "1871", "2697")
    ]
    development.write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(prepare, "DEV_SHA256", hashlib.sha256(development.read_bytes()).hexdigest())
    license_path = tmp_path / "LICENSE"
    license_path.write_text("Synthetic license\n")
    return source, development, license_path, tmp_path / "datasets"


def test_complete_corpus_retains_grading_and_adds_development_tasks(inputs: tuple[Path, Path, Path, Path]) -> None:
    source, development, license_path, destination = inputs
    prepare.prepare(*inputs)
    tasks = [path for path in destination.iterdir() if path.is_dir()]
    assert len(tasks) == 454
    ordinary = destination / "dabstep-0001"
    assert (ordinary / "tests/scorer.py").read_bytes() == (source / "1/tests/scorer.py").read_bytes()
    assert (ordinary / "tests/test.sh").read_bytes() == (source / "1/tests/test.sh").read_bytes()
    assert (ordinary / "instruction.md").read_text() == prepare.PREAMBLE + (source / "1/instruction.md").read_text()
    expected_dockerfile = (prepare.ROOT / "task-template/environment/Dockerfile").read_text()
    assert all((task / "environment/Dockerfile").read_text() == expected_dockerfile for task in tasks)
    for task_id in ("1273", "1464", "1871", "2697"):
        task = destination / f"dabstep-{task_id}"
        assert f"Question {task_id}." in (task / "instruction.md").read_text()
        assert "New guidelines." in (task / "instruction.md").read_text()
        assert "\nA\\B\nC\nANSWER_EOF\n" in (task / "tests/test.sh").read_text()
        assert "\nA\\B\nC\nANSWER_EOF\n" in (task / "solution/solve.sh").read_text()
        metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]
        assert metadata["source_task_id"] == task_id
        assert metadata["difficulty"] == "hard"
        assert metadata["difficulty_level"] == 4
    assert tomllib.loads((ordinary / "task.toml").read_text())["metadata"]["difficulty_level"] == 1
    assert (ordinary / "tests/test.sh").stat().st_mode & 0o111 == 0o111
    assert (ordinary / "solution/solve.sh").stat().st_mode & 0o111 == 0o111
    assert (destination / "UPSTREAM-LICENSE.txt").read_bytes() == license_path.read_bytes()
    assert (destination / "UPSTREAM-README.md").read_bytes() == (source / "README.md").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        prepare.prepare(source, development, license_path, destination)


def test_wrong_development_digest_is_rejected(inputs: tuple[Path, Path, Path, Path]) -> None:
    inputs[1].write_text("changed\n")
    with pytest.raises(ValueError, match="digest"):
        prepare.prepare(*inputs)
    assert not inputs[3].exists()


def test_incomplete_harbor_snapshot_is_rejected(inputs: tuple[Path, Path, Path, Path]) -> None:
    (inputs[0] / "450").rename(inputs[0] / "non-task")
    with pytest.raises(ValueError, match="found 449"):
        prepare.prepare(*inputs)
    assert not inputs[3].exists()


def test_failed_preparation_does_not_publish_partial_dataset(inputs: tuple[Path, Path, Path, Path]) -> None:
    (inputs[0] / "5/instruction.md").unlink()
    with pytest.raises(FileNotFoundError):
        prepare.prepare(*inputs)
    assert not inputs[3].exists()
    assert not list(inputs[3].parent.glob("tmp*"))


def test_command_downloads_only_pinned_public_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, str]]] = []
    git_calls: list[list[str]] = []
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    monkeypatch.setattr(prepare.subprocess, "run", lambda command, check: git_calls.append(command))
    monkeypatch.setattr(
        prepare, "hf_hub_download", lambda repo, filename, **kwargs: calls.append((repo, filename, kwargs)) or filename
    )
    published = []
    monkeypatch.setattr(prepare, "prepare", lambda *args: published.append(args))
    prepare.main()
    assert calls == [
        ("adyen/DABstep", "data/tasks/dev.jsonl", {"repo_type": "dataset", "revision": prepare.OFFICIAL_REVISION}),
        ("adyen/DABstep", "LICENSE", {"repo_type": "dataset", "revision": prepare.OFFICIAL_REVISION}),
    ]
    [arguments] = published
    source = arguments[0]
    assert arguments[1:] == (Path("data/tasks/dev.jsonl"), Path("LICENSE"), tmp_path / "datasets")
    assert git_calls == [
        [
            "git",
            "clone",
            "--quiet",
            "--no-checkout",
            "https://huggingface.co/datasets/AdithyaSK/dabstep-harbor",
            str(source),
        ],
        ["git", "-C", str(source), "checkout", "--quiet", prepare.HARBOR_REVISION],
    ]
    assert not source.parent.exists()


def test_script_entrypoint(monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*args: object, **kwargs: object) -> str:
        raise RuntimeError("download reached")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", stop)
    with pytest.raises(RuntimeError, match="download reached"):
        runpy.run_path(str(Path(prepare.__file__)), run_name="__main__")
