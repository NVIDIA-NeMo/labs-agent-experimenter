# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for readable Experimenter cache filenames and current-format lookups."""

import hashlib
from pathlib import Path

from pydantic import BaseModel

from experimenter.experimenter.components import cache


class _CachedRecord(BaseModel):
    value: str


def test_cache_filenames_are_readable_and_stable() -> None:
    """Each cache record type has a short readable name and exact hash suffix."""
    assert cache.agent_hash("<my_agent_id>", display_name="<my_agent_display_name>") == (
        "agent-analysis-my-agent-display-name--b3475eedbcd9bd0198fd629ab7914e1e27ce98c3a1f8798e64f8ad408517c07a"
    )
    assert cache.task_hash("<my_task_name>", display_name="<my_task_display_name>") == (
        "reference-trajectory-my-task-display-name--edc35a9d1b321cd8c37fc57851190a8b1c819aa1964c7ff0acddbfd73baf5323"
    )
    assert cache.trace_uri_hash("<my_trace_uri>", display_name="<my_trace_display_name>") == (
        "trace-analysis-my-trace-display-name--7ef2a4c826ef008a1dd87320c1be83fb9717a0ba7bb05ff9f73a3d4d70bf54a9"
    )


def test_cache_collisions_keep_entries_separate(tmp_path: Path) -> None:
    """Matching readable labels cannot collide because their suffixes differ."""
    first = cache.trace_uri_hash("x", display_name="a-1")
    second = cache.trace_uri_hash("y", display_name="a-1")

    cache.store(tmp_path, first, _CachedRecord(value="x"))
    cache.store(tmp_path, second, _CachedRecord(value="y"))

    assert first != second
    assert cache.load(tmp_path, first, _CachedRecord) == _CachedRecord(value="x")
    assert cache.load(tmp_path, second, _CachedRecord) == _CachedRecord(value="y")


def test_load_ignores_an_existing_hash_only_cache_entry(tmp_path: Path) -> None:
    """Old cache filenames do not override the current key."""
    identity = "agent-a:evaluation:eval-1"
    key = cache.agent_hash(identity, display_name="agent-a")
    legacy_key = f"agent-{hashlib.sha256(identity.encode()).hexdigest()}"
    legacy_path = cache._cache_path(tmp_path, legacy_key)
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text('{"value": "legacy"}', encoding="utf-8")

    assert cache.load(tmp_path, key, _CachedRecord) is None
    cache.store(tmp_path, key, _CachedRecord(value="current"))
    assert cache.load(tmp_path, key, _CachedRecord) == _CachedRecord(value="current")
    assert legacy_path.read_text() == '{"value": "legacy"}'
