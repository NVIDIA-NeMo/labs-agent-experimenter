# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify repository policies against developer and publication workflows."""

import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest
from hatchling.builders.sdist import SdistBuilder
from hatchling.builders.wheel import WheelBuilder

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("layout", ["checkout", "worktrees/task"], ids=["plain-checkout", "worktree"])
def test_sdist_excludes_personal_files_in_any_checkout(tmp_path: Path, layout: str) -> None:
    checkout = tmp_path / layout
    checkout.mkdir(parents=True)
    for name in [".gitignore", "pyproject.toml"]:
        (checkout / name).write_text((ROOT / name).read_text())
    local = [
        "AGENTS.local.md",
        "CLAUDE.local.md",
        ".env.local",
        "model.env",
        ".claude/settings.local.json",
        ".idea/workspace.xml",
        ".venv-3.12/example.txt",
        "node_modules/example/index.js",
        "worktrees/task/local.txt",
        ".nemo-optimizer/experiments/private.json",
        "examples/agent/.nemo-optimizer/experiments/private.json",
        ".experimenter/experiments/private.json",
        "examples/agent/.experimenter/experiments/private.json",
        ".experiment-legacy/experiments/private.json",
        "examples/agent/.experiment-legacy/experiments/private.json",
    ]
    public = [".env.example", "README.md", "docs/reproduction.md"]
    for name in [*local, *public]:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder\n")
    output = tmp_path / "dist"
    output.mkdir()
    artifact = next(SdistBuilder(str(checkout)).build(directory=str(output), versions=["standard"]))
    with tarfile.open(artifact) as archive:
        names = {name.partition("/")[2] for name in archive.getnames()}
    assert not (set(local) & names)
    assert set(public) <= names


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        pytest.param(path, True, id=path)
        for path in [
            "AGENTS.local.md",
            "CLAUDE.local.md",
            ".claude/settings.local.json",
            ".env.local",
            "examples/agent/.env.local",
            ".idea/workspace.xml",
            ".venv-3.12/bin/python",
            "venv-test/bin/python",
            "worktrees/task/code.py",
            "nested/worktrees/task/code.py",
            "node_modules/example/index.js",
            "nested/node_modules/example/index.js",
            ".experimenter/experiments/private.json",
            "examples/agent/.experimenter/experiments/private.json",
            ".experiment-legacy/experiments/private.json",
            "examples/agent/.experiment-legacy/experiments/private.json",
            ".nemo-optimizer/experiments/private.json",
            "examples/agent/.nemo-optimizer/experiments/private.json",
        ]
    ]
    + [
        pytest.param(path, False, id=path)
        for path in [
            ".env.example",
            "examples/agent/.env.example",
            "experiments/results/new-benchmark/new-run/result.json",
        ]
    ],
)
def test_local_files_are_ignored_and_publishable_files_are_visible(path: str, ignored: bool) -> None:
    completed = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--no-index", "-q", path], cwd=ROOT
    )
    assert completed.returncode == (0 if ignored else 1)


@pytest.mark.parametrize("signed", [True, False], ids=["signed", "unsigned"])
def test_ci_requires_sign_off_for_each_commit(tmp_path: Path, signed: bool) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path,
            text=True,
        ).strip()

    git("init")
    git("commit", "--allow-empty", "-m", "test: base")
    base = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "fix: change", *(["-s"] if signed else []))
    git("commit", "--allow-empty", "-s", "-m", "fix: another change")
    completed = subprocess.run(
        ["bash", str(ROOT / "tools/ci/check-dco.sh"), base, "HEAD"], cwd=tmp_path, capture_output=True
    )
    assert completed.returncode == (0 if signed else 1)
    assert (b"missing a DCO sign-off" in completed.stderr) is not signed
    assert subprocess.run(["bash", str(ROOT / "tools/ci/check-dco.sh"), base, base], cwd=tmp_path).returncode == 0
    assert (
        subprocess.run(
            ["bash", str(ROOT / "tools/ci/check-dco.sh"), "invalid", "HEAD"], cwd=tmp_path, capture_output=True
        ).returncode
        != 0
    )


def test_ci_sign_off_check_skips_branch_update_merges(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path,
            text=True,
        ).strip()

    def check(base: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["bash", str(ROOT / "tools/ci/check-dco.sh"), base, "HEAD"], cwd=tmp_path, capture_output=True
        )

    git("init", "-b", "main")
    git("commit", "--allow-empty", "-s", "-m", "test: base")
    git("switch", "-c", "feature")
    git("commit", "--allow-empty", "-s", "-m", "fix: change")
    git("switch", "main")
    git("commit", "--allow-empty", "-s", "-m", "fix: change on main")
    main = git("rev-parse", "HEAD")
    git("switch", "feature")
    # Like GitHub's "Update branch": a merge commit without a sign-off.
    git("merge", "--no-ff", "--no-edit", "main")
    assert check(main).returncode == 0

    git("commit", "--allow-empty", "-m", "fix: unsigned after update")
    completed = check(main)
    assert completed.returncode == 1
    assert b"missing a DCO sign-off" in completed.stderr


@pytest.mark.parametrize("builder_type", [SdistBuilder, WheelBuilder])
def test_release_archives_exclude_prepared_benchmarks(
    tmp_path: Path, builder_type: type[SdistBuilder] | type[WheelBuilder]
) -> None:
    checkout = tmp_path / "worktrees/release"
    checkout.mkdir(parents=True)
    (checkout / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text())
    authored = [
        "benchmarks/digbench/task-template/instruction.md",
        "experiments/digbench-baseline.yaml",
        "src/experimenter/cli.py",
        "framework-skills/example/SKILL.md",
        "benchmarks/smoke/baselines/nooa/main.py",
        "benchmarks/smoke/baselines/nooa/ETHOS.md",
        "benchmarks/smoke/dataset/_shared/records.json",
        "benchmarks/smoke/dataset/task-template/instruction.md",
        "benchmarks/smoke/dataset/tasks.json",
        "benchmarks/smoke/scripts/build_image.py",
        "benchmarks/smoke/optimizer.yaml",
        "benchmarks/smoke/README.md",
    ]
    generated = [
        "benchmarks/smoke/datasets/smoke-g1-lookup-ada/task.toml",
        "benchmarks/smoke/dataset/groups/g1-aggregation/train/lookup-ada/task.toml",
        "benchmarks/digbench/datasets/digbench__p-1/task.toml",
        "benchmarks/tau-banking/datasets/tau2-banking-knowledge-001/task.toml",
        "benchmarks/agent/.experimenter/experiments/private.json",
        "benchmarks/agent/.experiment-legacy/experiments/private.json",
        "benchmarks/agent/.nemo-optimizer/experiments/private.json",
        "src/experimenter/.experimenter/private.json",
        "src/experimenter/.experiment-legacy/private.json",
        "src/experimenter/.nemo-optimizer/private.json",
    ]
    for name in [*authored, *generated]:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder\n")
    # Git exports retain dataset links but omit their untracked prepared targets.
    dataset_links = ["benchmarks/linked/datasets", "benchmarks/missing/datasets"]
    for name, target in zip(dataset_links, ["../digbench/datasets", "../unprepared/datasets"], strict=True):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)
    output = tmp_path / "dist"
    output.mkdir()
    artifact = next(builder_type(str(checkout)).build(directory=str(output), versions=["standard"]))
    if builder_type is SdistBuilder:
        with tarfile.open(artifact) as archive:
            names = {name.partition("/")[2] for name in archive.getnames()}
    else:
        with zipfile.ZipFile(artifact) as archive:
            names = set(archive.namelist())
    assert not (set(generated) & names)
    assert not any(name == link or name.startswith(f"{link}/") for link in dataset_links for name in names)
    assert not any(name.startswith("experimenter/assets/smoke-agent/") for name in names)
    assert {name for name in authored if name.startswith("benchmarks/smoke/")} <= names
    assert "benchmarks/digbench/task-template/instruction.md" in names
    assert "experiments/digbench-baseline.yaml" in names
