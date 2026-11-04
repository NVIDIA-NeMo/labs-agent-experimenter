# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from nooa import TextSkill
from nooa.skill_registry import SkillRegistry


def load_framework_skills(registry: SkillRegistry, dirs: list[Path]) -> None:
    """Register TextSkills from user-provided framework skill directories."""
    for skill_dir in dirs:
        if not skill_dir.is_dir():
            continue
        if (skill_dir / "SKILL.md").exists() or (skill_dir / "skill.md").exists():
            skill = TextSkill(path=skill_dir)
            registry.register(f"ext.{skill.id}", skill)
    registry.activate(["ext.*"])


def active_skills_prompt(registry: SkillRegistry) -> str | None:
    """Render only host-activated skills, without advertising global entry points."""
    lines: list[str] = []
    for name in registry.activated():
        if name.startswith("cmd."):
            continue
        skill = registry[name]
        attr = name.rsplit(".", maxsplit=1)[-1].replace("-", "_")
        description = (type(skill).__doc__ or "").strip().split("\n", maxsplit=1)[0][:65]
        lines.append(f"  self.{attr:18s} {description}")
    if not lines:
        return None
    return "\n".join(
        [
            "Active Skills (already active; use via self.<attr>, docs via doc(self.<attr>)):",
            *lines,
        ]
    )
