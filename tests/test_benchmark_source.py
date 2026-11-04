# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for immutable benchmark source exports."""

import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.models.task.id import GitTaskId

from benchmarks import runner, source


def test_lfs_fetch_initializes_a_fresh_mirror_missing_object_store(tmp_path: Path, monkeypatch) -> None:
    repository = tmp_path / "fresh.git"
    repository.mkdir()
    media = tmp_path / "configured-lfs-storage" / "objects"
    payload = b"first-host scenario"
    oid = hashlib.sha256(payload).hexdigest()
    root = tmp_path / "export"
    root.mkdir()
    pointer = root / "scenario.bin"
    pointer.write_bytes(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(payload)}\n".encode())
    monkeypatch.setattr(source, "_git", lambda *args: f"LocalMediaDir={media}\n")

    def fetch(command, **kwargs):
        assert command[3:6] == ["lfs", "fetch", "origin"]
        target = media / oid[:2] / oid[2:4] / oid
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(source.subprocess, "run", fetch)

    source._hydrate_lfs_objects(repository, "a" * 40, root)

    assert pointer.read_bytes() == payload


def test_hydrate_lfs_objects_replaces_exported_pointer(tmp_path: Path, monkeypatch) -> None:
    repository = tmp_path / "repository.git"
    payload = b"compressed scenario payload"
    oid = hashlib.sha256(payload).hexdigest()
    object_path = repository / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(payload)
    root = tmp_path / "export"
    relative_path = Path("gaia2/tasks/task-a/environment/scenario.json.gz")
    pointer = root / relative_path
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(payload)}\n".encode())
    commands: list[list[str]] = []

    def fetch(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(source.subprocess, "run", fetch)
    monkeypatch.setattr(source, "_git", lambda *args: f"LocalMediaDir={repository / 'lfs/objects'}\n")

    source._hydrate_lfs_objects(repository, "a" * 40, root)

    assert pointer.read_bytes() == payload
    assert commands == []


def test_hydrate_git_task_sources_overlays_lfs_hydrated_task(tmp_path: Path, monkeypatch) -> None:
    dataset = tmp_path / "dataset"
    task_name = "task-a"
    destination = dataset / task_name
    destination.mkdir(parents=True)
    (destination / "task.toml").write_text("", encoding="utf-8")
    (destination / "scenario.bin").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    task = GitTaskId(
        git_url="https://example.test/registry.git",
        git_commit_id="a" * 40,
        path=Path("tasks/task-a"),
    )
    exports: list[tuple[str, tuple[str, ...]]] = []

    def export(repository: Path, commit: str, destination: Path, *, source_paths: list[str]) -> Path:
        assert repository == tmp_path / "repository.git"
        exports.append((commit, tuple(source_paths)))
        source_task = destination / "tasks" / task_name
        source_task.mkdir(parents=True)
        (source_task / "task.toml").write_text("", encoding="utf-8")
        (source_task / "instruction.md").write_text("hydrated task\n", encoding="utf-8")
        (source_task / "environment").mkdir()
        (source_task / "environment" / "scenario.json.gz").write_bytes(b"scenario bytes")
        return destination

    monkeypatch.setattr(runner, "export_git_tree", export)

    hydrated = runner._hydrate_git_task_sources(
        dataset,
        {"train": [task_name], "validation": [], "test": []},
        SimpleNamespace(task_ids=[task]),
        registry_repository="https://example.test/registry.git",
        registry_commit="b" * 40,
        git_repository=tmp_path / "repository.git",
        cache_dir=tmp_path / "cache",
    )

    assert not (destination / "instruction.md").exists()
    assert (hydrated / task_name / "instruction.md").read_text(encoding="utf-8") == "hydrated task\n"
    assert (hydrated / task_name / "environment" / "scenario.json.gz").read_bytes() == b"scenario bytes"
    assert exports == [("a" * 40, ("tasks/task-a",))]


@pytest.mark.parametrize("changed_input", ["registry_commit", "repository", "task_commit", "path", "version"])
def test_task_source_cache_invalidates_both_layers(tmp_path: Path, monkeypatch, changed_input: str) -> None:
    dataset = tmp_path / "dataset"
    original = dataset / "task-a"
    original.mkdir(parents=True)
    (original / "task.toml").touch()
    (original / "scenario.bin").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    cache = tmp_path / "cache"
    legacy_key = runner._json_digest({"commit": "a" * 40, "paths": ["tasks/task-a"]})
    legacy = cache / "lfs-task-sources" / legacy_key
    legacy.mkdir(parents=True)
    exports: list[Path] = []

    def export(repository: Path, commit: str, destination: Path, *, source_paths: list[str]) -> Path:
        assert destination != legacy
        if not destination.is_dir():
            exports.append(destination)
            task_root = destination / source_paths[0]
            task_root.mkdir(parents=True)
            (task_root / "task.toml").touch()
            (task_root / "scenario.bin").write_bytes(b"hydrated payload")
        return destination

    monkeypatch.setattr(runner, "export_git_tree", export)

    def hydrate(*, changed: bool = False) -> Path:
        repository = (
            "https://example.test/other.git"
            if changed and changed_input == "repository"
            else "https://example.test/registry.git"
        )
        task = GitTaskId(
            git_url=repository,
            git_commit_id=("c" if changed and changed_input == "task_commit" else "a") * 40,
            path=Path("other/task-a" if changed and changed_input == "path" else "tasks/task-a"),
        )
        return runner._hydrate_git_task_sources(
            dataset,
            {"train": ["task-a"], "validation": [], "test": []},
            SimpleNamespace(task_ids=[task]),
            registry_repository=repository,
            registry_commit=("d" if changed and changed_input == "registry_commit" else "b") * 40,
            git_repository=tmp_path / "repository.git",
            cache_dir=cache,
        )

    first = hydrate()
    assert hydrate() == first
    assert len(exports) == 1
    if changed_input == "version":
        monkeypatch.setattr(runner, "_TASK_SOURCE_CACHE_VERSION", runner._TASK_SOURCE_CACHE_VERSION + 1)
    second = hydrate(changed=True)
    assert second != first
    assert len(exports) == 2
    assert hydrate(changed=True) == second
    assert len(exports) == 2
    assert (second / "task-a/scenario.bin").read_bytes() == b"hydrated payload"
