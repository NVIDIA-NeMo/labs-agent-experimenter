# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The standalone package exposes its bundled skills directly."""

from __future__ import annotations

from pathlib import Path

from experimenter.skills import skills_dir


def test_owned_skill_directory_contains_the_retained_skills() -> None:
    """Bundled reasoning skills are usable without a Platform registry."""
    resolved = skills_dir()
    assert isinstance(resolved, Path), f"skills_dir() returned {resolved!r} (not Path)"
    assert (resolved / "terminator").is_dir(), (
        f"expected a 'terminator' subdir under {resolved!r} -- got {list(resolved.iterdir())}"
    )
