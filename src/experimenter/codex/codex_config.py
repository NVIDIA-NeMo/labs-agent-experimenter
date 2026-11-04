# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run's Codex configuration: permission profile, harness entry and loop settings.

Codex reads it from the run's private ``CODEX_HOME``, which the sandbox cannot read,
so the harness token in it stays out of the agent's reach. The user's own
``~/.codex`` is never touched; the user logs in under the run's ``CODEX_HOME`` once.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import tomlkit

from experimenter.codex.config import CodexSettings
from experimenter.codex.harness import SERVER_NAME
from experimenter.codex.layout import RunLayout

PERMISSIONS_PROFILE = "experimenter"
PROVIDER = "experimenter-endpoint"


def sandbox_variables(layout: RunLayout) -> dict[str, str]:
    """What every sandboxed shell needs: private HOME and TMPDIR, and uv working offline.

    The sandbox has no network, so ``uv run --project agents/agent-N`` resolves from the cache
    ``prepare`` filled from agent-0, with the system Python.
    """
    return {
        "HOME": str(layout.home),
        "TMPDIR": str(layout.scratch),
        "UV_CACHE_DIR": str(layout.uv_cache),
        "UV_OFFLINE": "1",
        "UV_PYTHON_PREFERENCE": "only-system",
    }


def codex_config(
    layout: RunLayout,
    settings: CodexSettings,
    *,
    harness_url: str,
    harness_token: str,
    codex_install: Path,
    readable: Sequence[Path] = (),
    model_catalog: Path | None = None,
) -> tomlkit.TOMLDocument:
    """Build ``config.toml`` for the run's ``CODEX_HOME``.

    Without ``settings.provider`` Codex uses the user's own login. With one, it uses that
    endpoint, the routed ``model_catalog`` and the key in ``layout.codex_token``.
    """
    document = tomlkit.document()
    document.add(tomlkit.comment("Written by `experimenter codex prepare`; prepare again rather than editing."))
    if settings.model is not None:
        document["model"] = settings.model
    if settings.reasoning_effort is not None:
        document["model_reasoning_effort"] = settings.reasoning_effort
    if settings.provider is not None:
        if model_catalog is None:
            raise ValueError("an endpoint provider needs the routed model catalog")
        document["model_provider"] = PROVIDER
        document["model_catalog_json"] = str(model_catalog)
    # `never`: a command the sandbox refuses stays refused, escalation requests included.
    document["approval_policy"] = settings.approval_policy
    if settings.approvals_reviewer is not None:
        document["approvals_reviewer"] = settings.approvals_reviewer
    document["default_permissions"] = PERMISSIONS_PROFILE
    # Codex 0.154 hides MCP tools behind a tool search that subagents cannot call; the
    # loop's role subagents evaluate, review and open task shells through the harness.
    document["mcp_tool_exposure"] = "direct"
    document["developer_instructions"] = (
        f"This session runs an Experimenter Codex optimization. Its loop inputs are in {layout.loop_inputs}; "
        "the `experimenter-codex` skill runs the loop."
    )
    features = tomlkit.table()
    features["goals"] = True
    # Codex runs at most 3 subagents at once by default; past that `spawn_agent` fails with
    # "agent thread limit reached". This per-session limit lifts it.
    multi_agent = tomlkit.table()
    multi_agent["max_concurrent_threads_per_session"] = settings.max_concurrent_subagents
    features["multi_agent_v2"] = multi_agent
    document["features"] = features

    permissions = tomlkit.table(is_super_table=True)
    profile = tomlkit.table()
    profile["description"] = "Experimenter Codex run: allowlisted reads, workspace writes, held-out denied."
    # No `extends`: the built-in profiles read the whole host, credential files included.
    filesystem = tomlkit.table()
    filesystem[":minimal"] = "read"
    # No `:slash_tmp`: the host's /tmp is shared, so scratch goes to the run's own TMPDIR.
    filesystem[str(layout.scratch)] = "write"
    filesystem[str(layout.home)] = "write"
    # The skills sit inside the writable HOME, where Codex discovers them, but stay read-only.
    filesystem[str(layout.home / ".agents")] = "read"
    filesystem[str(layout.tools)] = "read"
    # bubblewrap starts Codex's own helper binary inside the sandbox.
    filesystem[str(codex_install)] = "read"
    filesystem[str(layout.inputs)] = "read"
    for path in readable:
        filesystem[str(path)] = "read"
    filesystem[str(layout.workspace)] = "write"
    filesystem[str(layout.train_tasks)] = "read"
    filesystem[str(layout.held_out)] = "deny"
    filesystem[str(layout.evaluator)] = "deny"
    profile["filesystem"] = filesystem
    network = tomlkit.table()
    network["enabled"] = False
    profile["network"] = network
    permissions[PERMISSIONS_PROFILE] = profile
    document["permissions"] = permissions

    shell_environment = tomlkit.table()
    shell_environment["inherit"] = "core"
    shell_environment["set"] = sandbox_variables(layout)
    document["shell_environment_policy"] = shell_environment

    servers = tomlkit.table(is_super_table=True)
    server = tomlkit.table()
    server["url"] = harness_url
    headers = tomlkit.inline_table()
    headers["Authorization"] = f"Bearer {harness_token}"
    server["http_headers"] = headers
    # Under approval_policy "never" an unapproved MCP call is cancelled.
    server["default_tools_approval_mode"] = "approve"
    server["startup_timeout_sec"] = 60
    server["tool_timeout_sec"] = 3600
    servers[SERVER_NAME] = server
    document["mcp_servers"] = servers

    if settings.provider is not None:
        providers = tomlkit.table(is_super_table=True)
        provider = tomlkit.table()
        provider["name"] = "Experimenter inference endpoint"
        provider["base_url"] = settings.provider.base_url.rstrip("/")
        provider["wire_api"] = settings.provider.wire_api
        # Codex's own key comes from a file the sandbox cannot read, not from its environment,
        # which every shell command inherits.
        auth = tomlkit.table()
        auth["command"] = "cat"
        auth["args"] = [str(layout.codex_token)]
        auth["refresh_interval_ms"] = 0
        provider["auth"] = auth
        providers[PROVIDER] = provider
        document["model_providers"] = providers

    projects = tomlkit.table(is_super_table=True)
    for path in (layout.workspace, layout.output):
        trusted = tomlkit.table()
        trusted["trust_level"] = "trusted"
        projects[str(path)] = trusted
    document["projects"] = projects
    return document


def set_harness_url(path: Path, url: str) -> None:
    """Point an existing run configuration at the harness's new address."""
    document = tomlkit.parse(path.read_text(encoding="utf-8"))
    document["mcp_servers"][SERVER_NAME]["url"] = url  # type: ignore[index]
    path.write_text(tomlkit.dumps(document), encoding="utf-8")
