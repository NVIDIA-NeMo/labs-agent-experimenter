# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``experimenter codex start``: open the user's Codex session for a prepared run.

It checks the run, then replaces itself with the Codex TUI: a clean environment
without the user's credentials, the run's private ``CODEX_HOME`` and the run's
working directory. Everything else (permission profile, harness, approvals) comes
from the run's ``config.toml``. ``--print`` shows the same command for running it by
hand.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

from codex_cli_bin import bundled_codex_path

from experimenter.codex.codex_config import sandbox_variables
from experimenter.codex.harness import load_config
from experimenter.codex.layout import RunLayout

# Codex's shells inherit its environment, so it starts with these and nothing else:
# no API keys, cloud credentials or tokens from the user's shell.
KEPT_VARIABLES = ("LANG", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME", "SHELL", "TERM", "COLORTERM", "TERM_PROGRAM")


def codex_binary() -> Path:
    """The Codex release this package pins; the permission profile and settings are tested against it."""
    return Path(bundled_codex_path())


def session_environment(layout: RunLayout, environment: Mapping[str, str]) -> dict[str, str]:
    kept = {name: environment[name] for name in KEPT_VARIABLES if name in environment}
    path = os.pathsep.join([str(layout.tools), environment.get("PATH", os.defpath)])
    return {**kept, **sandbox_variables(layout), "PATH": path, "CODEX_HOME": str(layout.codex_home)}


def session_command(*, resume: bool = False, arguments: Sequence[str] = ()) -> list[str]:
    return [str(codex_binary()), *(["resume", "--last"] if resume else []), *arguments]


def printable_command(layout: RunLayout, environment: Mapping[str, str], command: Sequence[str]) -> str:
    """The same launch as one shell line, for users who start Codex by hand."""
    variables = " ".join(f"{name}={shlex.quote(value)}" for name, value in sorted(environment.items()))
    return f"cd {shlex.quote(str(layout.output))} && env -i {variables} {shlex.join(command)}"


def harness_problem(layout: RunLayout, *, timeout: float = 3.0) -> str | None:
    """Why Codex could not reach the run's harness, or None when it can."""
    config = load_config(layout.harness_config)
    token = config.token_file.read_text(encoding="utf-8").strip()
    request = urllib.request.Request(
        f"http://127.0.0.1:{config.port}/mcp",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout):  # noqa: S310 - fixed localhost URL
            return None
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return "the process on the harness port refused the run's token; is another run's harness on it?"
        return None  # Any other answer comes from the harness itself: a plain GET is not an MCP call.
    except OSError:
        return f"nothing answers on 127.0.0.1:{config.port}; start `experimenter codex serve` first"


def login_problem(layout: RunLayout) -> str | None:
    """Why Codex is not logged in under the run's ``CODEX_HOME``, or None.

    A run prepared with an inference endpoint (``codex.provider``) needs no login.
    """
    if layout.codex_token.is_file():
        return None
    completed = subprocess.run(  # noqa: S603
        [str(codex_binary()), "login", "status"],
        env=session_environment(layout, os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return None
    return (
        "Codex is not logged in for this run; run "
        f"`CODEX_HOME={shlex.quote(str(layout.codex_home))} {shlex.quote(str(codex_binary()))} login`"
    )


def exec_session(layout: RunLayout, command: Sequence[str], environment: Mapping[str, str]) -> None:
    """Replace this process with Codex; Ctrl-C and exit then behave exactly as in plain Codex."""
    os.chdir(layout.output)
    os.execve(command[0], list(command), dict(environment))  # noqa: S606
