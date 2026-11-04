# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Codex path stands apart from NOOA, and its skills name only files and tools that exist."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from experimenter.codex.harness import build_server
from experimenter.skills import skills_dir

SKILL = skills_dir() / "experimenter-codex"
SETUP = skills_dir() / "experimenter-codex-setup"
MODULES = ("cli", "codex_config", "config", "finalize", "harness", "layout", "loop", "prepare", "start")


@pytest.mark.parametrize("module", MODULES)
def test_the_codex_path_never_loads_noaa(module: str) -> None:
    """Only an evaluation, inside the harness, imports Harbor's native evaluator (and with it NOOA)."""
    probe = f"import sys, experimenter.codex.{module}; print('nooa' in sys.modules)"

    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert completed.stdout.strip() == "False"


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text.split("---\n")[1])


def test_the_two_user_facing_skills_are_named_for_codex() -> None:
    assert _frontmatter(SKILL / "SKILL.md")["name"] == "experimenter-codex"
    assert _frontmatter(SETUP / "SKILL.md")["name"] == "experimenter-codex-setup"
    # Roles are references the loop hands to subagents, not skills Codex would list.
    assert not list((SKILL / "references").rglob("SKILL.md"))
    assert all(not path.read_text().startswith("---") for path in (SKILL / "references" / "roles").glob("*.md"))


def _documents() -> list[Path]:
    return [SKILL / "SKILL.md", SETUP / "SKILL.md", *(SKILL / "references").rglob("*.md")]


def test_every_role_reference_and_script_the_skill_names_exists() -> None:
    names = "\n".join(path.read_text(encoding="utf-8") for path in _documents())
    roles = set(re.findall(r"roles/([a-z-]+)\.md", names))
    # The setup skill also names a repository script, the smoke benchmark's image build.
    scripts = set(re.findall(r"(?<!benchmarks/smoke/)scripts/([a-z_]+)\.py", names))
    references = set(re.findall(r"references/([a-z-]+)\.md", names))

    assert roles and all((SKILL / "references" / "roles" / f"{role}.md").is_file() for role in roles)
    assert scripts and all((SKILL / "scripts" / f"{script}.py").is_file() for script in scripts)
    assert all((SKILL / "references" / f"{name}.md").is_file() for name in references)


def test_the_skills_name_only_tools_the_harness_serves() -> None:
    server, *_ = build_server_config_free()
    served = set(server._tool_manager._tools)  # noqa: SLF001
    text = "\n".join(path.read_text(encoding="utf-8") for path in _documents())

    named = set(re.findall(r"`(task_shell_[a-z]+|evaluate|status|wait|review)`", text))

    assert named and named <= served


def build_server_config_free():  # noqa: ANN201
    from experimenter.codex.harness import HarnessConfig, SplitConfig

    root = Path("/nonexistent")
    return build_server(
        HarnessConfig(
            output=root,
            agents_root=root,
            state_root=root,
            work_root=root,
            splits={"train": SplitConfig(dataset_dir=root, held_out=False)},
            port=0,
            token_file=root,
        )
    )


@pytest.mark.parametrize(
    "stale",
    [
        "nemo-experimentalist",
        "nemo-coding-agent-control",
        "_shared/",
        "coding-agent-bridge",
        "run_harbor",
        "harness-commands.md",
        "evaluation_backend",
        "entity_type",
    ],
)
def test_no_document_names_the_old_backends(stale: str) -> None:
    offenders = [str(path) for path in _documents() if stale in path.read_text(encoding="utf-8")]

    assert offenders == []


def test_the_skills_do_not_name_nooa() -> None:
    """Codex reads the skill in every run: it says what to do, not where a rule came from.

    How each step maps to the standard (NOOA-based) loop is in
    docs/experimenter-codex-maintenance.md. The lever cards are still NOOA-specific.
    """
    named = [
        str(path.relative_to(SKILL.parent))
        for root in (SKILL, SETUP)
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in {".md", ".py"}
        and "levers" not in path.parts
        and re.search(r"\bNOOA\b", path.read_text(encoding="utf-8"))
    ]

    assert named == []
