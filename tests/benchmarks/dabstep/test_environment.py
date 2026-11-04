# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DABstep fixture environments share the benchmark's build recipe."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/experimenter/fixtures/rationalizer_e2e/tasks"
TASK_NAMES = (
    "dabstep-0005",
    "dabstep-0049",
    "dabstep-0070",
    "dabstep-1273",
    "dabstep-1305",
    "dabstep-1464",
    "dabstep-1681",
    "dabstep-1753",
    "dabstep-1871",
    "dabstep-2697",
)


def _recipe(path: Path) -> str:
    """Read a Dockerfile while allowing its copyright notice to vary."""
    return "".join(
        line for line in path.read_text().splitlines(keepends=True) if not line.startswith("# SPDX-FileCopyrightText:")
    )


def test_fixture_environments_cover_development_tasks() -> None:
    assert tuple(sorted(path.name for path in FIXTURES.glob("dabstep-*"))) == TASK_NAMES


@pytest.mark.parametrize("task_name", TASK_NAMES, ids=TASK_NAMES)
def test_fixture_environment_matches_task_template(task_name: str) -> None:
    template = ROOT / "benchmarks/dabstep/task-template/environment/Dockerfile"
    fixture = FIXTURES / task_name / "environment/Dockerfile"
    assert _recipe(fixture) == _recipe(template)
