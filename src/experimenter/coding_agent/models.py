# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Codex model metadata for routed model names, shared by every Codex path.

Codex needs catalog metadata (instructions, context window, capabilities) for the model
it runs. A routed name such as ``openai/openai/gpt-5.6-terra`` is unknown to it, so the
catalog aliases it to the pinned binary's own entry for the name's last segment.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from codex_cli_bin import bundled_codex_path


def bundled_model_catalog(home: Path) -> dict[str, Any]:
    """Read the catalog that matches the pinned Codex binary and its prompts."""
    catalog_home = home / "catalog-source-home"
    catalog_home.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "CODEX_HOME": str(catalog_home)}
    completed = subprocess.run(  # noqa: S603
        [str(bundled_codex_path()), "debug", "models"],
        check=True,
        capture_output=True,
        env=environment,
        text=True,
        timeout=60,
    )
    return json.loads(completed.stdout)


def write_routed_model_catalog(home: Path, model: str, *, supports_parallel_tool_calls: bool) -> Path:
    """Alias a routed model to the bundled metadata for its terminal slug."""
    catalog = bundled_model_catalog(home)
    source_slug = model.rsplit("/", maxsplit=1)[-1]
    try:
        source = next(entry for entry in catalog["models"] if entry["slug"] == source_slug)
    except (KeyError, StopIteration) as exc:
        raise RuntimeError(f"Bundled Codex catalog has no metadata for routed model {model!r}") from exc
    path = home / "model-catalog.json"
    routed = {**source, "slug": model, "supports_parallel_tool_calls": supports_parallel_tool_calls}
    path.write_text(json.dumps({"models": [routed]}, indent=2) + "\n", encoding="utf-8")
    return path
