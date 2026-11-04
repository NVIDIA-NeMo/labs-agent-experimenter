# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned sources must resolve to a standalone project inside their checkout."""

from pathlib import Path

import pytest

from benchmarks import source


def test_project_path_cannot_escape_through_a_symlink(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (checkout / "project").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="inside its checkout"):
        source.experimenter_project(checkout, "project")


def test_historical_platform_project_is_rejected_before_environment_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "nmp-workspace"\n', encoding="utf-8")
    monkeypatch.setattr(source.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("environment sync started"))

    with pytest.raises(RuntimeError, match="not a standalone Experimenter project"):
        source.pinned_environment(tmp_path)
