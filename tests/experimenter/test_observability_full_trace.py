# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full local traces retain the values that compact traces summarize."""

from pathlib import Path

import pytest

from experimenter.experimenter import observability


def test_full_trace_removes_an_existing_compacting_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    delegate = object()
    compacting_hook = observability._EntityCompactingHooks(delegate)
    selected_hooks: list[object] = []
    monkeypatch.setattr(observability, "enable_tracing", lambda **_: None)
    monkeypatch.setattr(observability, "get_hooks", lambda: compacting_hook)
    monkeypatch.setattr(observability, "set_hooks", selected_hooks.append)
    monkeypatch.setattr(observability.nooa_tracing, "_hooks", compacting_hook)

    result = observability.setup_experimenter_observability(output_dir=tmp_path, full_trace=True)

    assert result.trace_dir.is_dir()
    assert selected_hooks == [delegate]
    assert observability.nooa_tracing._hooks is delegate


def test_default_trace_still_installs_compaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installed: list[bool] = []
    monkeypatch.setattr(observability, "enable_tracing", lambda **_: None)
    monkeypatch.setattr(observability, "_install_entity_compaction", lambda: installed.append(True))

    observability.setup_experimenter_observability(output_dir=tmp_path)

    assert installed == [True]
