# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral coverage for the candidate-owned Python quality gate."""

from __future__ import annotations

import asyncio
import os
import shlex
from pathlib import Path

import pytest
from nooa.tools import ShellResult

from experimenter.experimenter.components.candidate_quality import check_candidate_quality, python_source_snapshot
from experimenter.experimenter.components.coder import CodeEditBuilder, CodeEditBuilderConfig
from experimenter.experimenter.components.proposer import CodeChange
from experimenter.experimenter.components.tools import GuardedShellTools


@pytest.fixture
def candidate_dir(tmp_path: Path) -> Path:
    """Create a minimal candidate with a valid dependency lock."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "quality-fixture"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n', encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text(
        'version = 1\nrevision = 3\nrequires-python = ">=3.12"\n\n'
        '[[package]]\nname = "quality-fixture"\nversion = "0.1.0"\nsource = { virtual = "." }\n',
        encoding="utf-8",
    )
    return tmp_path


def _write_tests(workdir: Path, assertion: str) -> None:
    directory = workdir / "candidate_tests"
    directory.mkdir(exist_ok=True)
    (directory / "test_agent.py").write_text(
        f"from agent import value\n\n\ndef test_value():\n    {assertion}\n", encoding="utf-8"
    )


def test_python_source_snapshot(tmp_path: Path) -> None:
    """Snapshots include nested source and tests, excluding environments and symlinks."""
    for name in ("agent.py", "helpers/rules.py", "candidate_tests/test_rules.py", ".venv/ignored.py", "notes.md"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "linked.py").symlink_to(tmp_path / "agent.py")

    assert set(python_source_snapshot(tmp_path)) == {"agent.py", "helpers/rules.py", "candidate_tests/test_rules.py"}


@pytest.mark.parametrize(
    ("source", "tests", "expected", "expected_calls"),
    [
        pytest.param(None, None, None, 0, id="unchanged-source-needs-no-checks"),
        pytest.param("value = 1\n", None, "Add focused", 0, id="source-requires-candidate-owned-tests"),
        pytest.param("value=1\n", "assert value == 1", "format --check", 1, id="unformatted-source-blocks-promotion"),
        pytest.param(
            "import os\n\nvalue = 1\n", "assert value == 1", "check --isolated", 2, id="lint-error-blocks-promotion"
        ),
        pytest.param("value = 1\n", "assert value == 2", "pytest -q", 3, id="failing-test-blocks-promotion"),
        pytest.param("value = 1\n", "assert value == 1", None, 3, id="formatted-tested-source-is-ready"),
    ],
)
async def test_candidate_quality(
    candidate_dir: Path, source: str | None, tests: str | None, expected: str | None, expected_calls: int
) -> None:
    """Real Ruff and pytest processes validate a minimal locked candidate project."""
    tmp_path = candidate_dir
    if source is not None:
        (tmp_path / "agent.py").write_text(source, encoding="utf-8")
    if tests is not None:
        _write_tests(tmp_path, tests)
    calls: list[str] = []

    async def run(command: str) -> ShellResult:
        calls.append(command)
        process = await asyncio.create_subprocess_exec(
            *shlex.split(command),
            cwd=tmp_path,
            env={**os.environ, "UV_OFFLINE": "1"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
        return ShellResult(stdout=stdout.decode(), stderr=stderr.decode(), returncode=process.returncode)

    result = await check_candidate_quality(tmp_path, {}, run=run)

    if expected is None:
        assert result is None
    else:
        assert result is not None and expected in result
    assert len(calls) == expected_calls


async def test_deleted_source_still_requires_tests(tmp_path: Path) -> None:
    """Deleting Python behavior does not bypass the gate."""

    async def unused(command: str) -> ShellResult:
        raise AssertionError(command)

    result = await check_candidate_quality(tmp_path, {"agent.py": b"value = 1\n"}, run=unused)

    assert result is not None and "Add focused" in result


async def test_deleted_source_checks_inherited_tests(tmp_path: Path) -> None:
    """A deletion-only change still checks the inherited candidate test suite."""
    directory = tmp_path / "candidate_tests"
    directory.mkdir()
    test = directory / "test_removal.py"
    test.write_text("def test_removed_api():\n    pass\n", encoding="utf-8")
    original = {**python_source_snapshot(tmp_path), "removed.py": b"value = 1\n"}
    calls: list[str] = []

    async def run(command: str) -> ShellResult:
        calls.append(command)
        return ShellResult(stdout="passed", stderr="", returncode=0)

    assert await check_candidate_quality(tmp_path, original, run=run) is None
    assert len(calls) == 3
    assert str(test) in shlex.split(calls[0])
    assert str(directory) == shlex.split(calls[-1])[-1]


async def test_benchmark_tests_do_not_satisfy_candidate_test_requirement(tmp_path: Path) -> None:
    """The gate cannot substitute protected benchmark tests for generated unit tests."""
    (tmp_path / "agent.py").write_text("value = 1\n", encoding="utf-8")
    protected = tmp_path / "tests"
    protected.mkdir()
    (protected / "test_verifier.py").write_text("raise AssertionError('must not run')\n", encoding="utf-8")
    calls: list[str] = []

    async def run(command: str) -> ShellResult:
        calls.append(command)
        return ShellResult(stdout="", stderr="", returncode=0)

    result = await check_candidate_quality(tmp_path, {}, run=run)

    assert result is not None and "Add focused" in result
    assert calls == []


@pytest.mark.parametrize(
    ("behavior", "repair_budget", "expected_reviews", "fails"),
    [
        pytest.param("no-repair", 0, 0, True, id="no-budget-rejects-quality-failure"),
        pytest.param("false-ready", 1, 1, True, id="model-readiness-cannot-bypass-checks"),
        pytest.param("repair", 1, 2, False, id="repaired-tests-allow-promotion"),
        pytest.param("corrupt-final", 0, 1, True, id="final-review-edits-are-rechecked"),
        pytest.param("inconclusive", 0, 1, False, id="integration-uncertainty-still-requires-clean-code"),
    ],
)
async def test_builder_quality_gate(
    candidate_dir: Path, behavior: str, repair_budget: int, expected_reviews: int, fails: bool
) -> None:
    """Builder repairs are bounded and every promotion path enforces actual checks."""
    workdir = candidate_dir
    source = workdir / "agent.py"
    source.write_text("value = 1\n", encoding="utf-8")
    original = python_source_snapshot(workdir)
    if behavior != "corrupt-final":
        source.write_text("value = 2\n", encoding="utf-8")
    if behavior == "inconclusive":
        _write_tests(workdir, "assert value == 2")
    reviews: list[str | None] = []

    class ReviewingBuilder(CodeEditBuilder):
        async def _refine_subproblem_with_scripts(
            self, *args: object, quality_feedback: str | None = None, **kwargs: object
        ) -> bool:
            reviews.append(quality_feedback)
            if behavior == "repair" and quality_feedback:
                _write_tests(workdir, "assert value == 2")
                return False
            if behavior == "corrupt-final":
                source.write_text("value=2\n", encoding="utf-8")
                _write_tests(workdir, "assert value == 2")
            return behavior != "inconclusive"

    builder = ReviewingBuilder(workspace=workdir, config=CodeEditBuilderConfig(max_fix_attempts=repair_budget))
    builder.shell = GuardedShellTools(cwd=workdir, init_command="export UV_OFFLINE=1")
    change = CodeChange(root_cause="incorrect behavior", optimization_type="add_tool", task_ids=[])
    if fails:
        with pytest.raises(RuntimeError, match="failed mandatory code-quality checks"):
            await builder.verify_change(workdir, "repair capability", change, [], original_sources=original)
    else:
        await builder.verify_change(workdir, "repair capability", change, [], original_sources=original)
    assert len(reviews) == expected_reviews
    if behavior == "repair":
        assert reviews[0] is not None and "Add focused" in reviews[0]
        assert reviews[1] is None
