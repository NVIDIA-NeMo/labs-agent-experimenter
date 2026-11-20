# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check generated Python changes before candidate promotion."""

from __future__ import annotations

import shlex
from collections.abc import Awaitable, Callable
from pathlib import Path

from nooa.tools import ShellResult
from ruff import find_ruff_bin

_EXCLUDED_DIRECTORIES = frozenset({".git", ".venv", ".runtime-cache", "__pycache__", "node_modules", "venv"})
TEST_DIRECTORY = "candidate_tests"


def python_source_snapshot(workdir: Path) -> dict[str, bytes]:
    """Return Python source contents without environments or runtime caches."""
    sources: dict[str, bytes] = {}
    for directory, directories, filenames in workdir.walk():
        directories[:] = [name for name in directories if name not in _EXCLUDED_DIRECTORIES]
        for filename in filenames:
            path = directory / filename
            if path.suffix == ".py" and not path.is_symlink():
                sources[path.relative_to(workdir).as_posix()] = path.read_bytes()
    return sources


async def check_candidate_quality(
    workdir: Path,
    original_sources: dict[str, bytes],
    *,
    run: Callable[[str], Awaitable[ShellResult]],
) -> str | None:
    """Return blocking diagnostics for changed Python files and candidate-owned tests.

    Checks use optimizer-owned Ruff settings and run tests in the candidate's
    locked dependency environment. Benchmark verifier tests are never selected.
    """
    sources = python_source_snapshot(workdir)
    changed = sorted(
        name for name in sources.keys() | original_sources.keys() if original_sources.get(name) != sources.get(name)
    )
    if not changed:
        return None
    tests = sorted(
        name for name in sources if Path(name).parts[0] == TEST_DIRECTORY and Path(name).name.startswith("test_")
    )
    if not tests:
        return f"Add focused test_*.py tests under {TEST_DIRECTORY}/ for the changed behavior before promotion."

    files = [str(workdir / name) for name in changed if name in sources] or [str(workdir / name) for name in tests]
    ruff = [str(find_ruff_bin())]
    commands = [
        [*ruff, "format", "--check", "--isolated", "--line-length", "120", *files],
        [*ruff, "check", "--isolated", "--select", "E4,E7,E9,F", *files],
        [
            "uv",
            "run",
            "--project",
            str(workdir),
            "--frozen",
            "--with",
            "pytest==9.1.1",
            "python",
            "-m",
            "pytest",
            "-q",
            "-c",
            "/dev/null",
            "-o",
            f"pythonpath={workdir}",
            "--confcutdir",
            str(workdir / TEST_DIRECTORY),
            str(workdir / TEST_DIRECTORY),
        ],
    ]
    for arguments in commands:
        command = shlex.join(arguments)
        result = await run(command)
        if not result.success:
            return f"Code-quality check failed: {command}\n{result.stdout[-6000:]}\n{result.stderr[-6000:]}"
    return None
