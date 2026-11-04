# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`experimenter codex start` opens Codex without the user's credentials, and only for a reachable harness."""

from __future__ import annotations

import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from experimenter.codex import start
from experimenter.codex.harness import HarnessConfig, SplitConfig
from experimenter.codex.layout import RunLayout


def test_codex_starts_without_the_users_credentials(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path)
    environment = {
        "PATH": "/usr/bin",
        "TERM": "xterm",
        "HOME": "/home/user",
        "TMPDIR": "/tmp",
        "INFERENCE_API_KEY": "sk-secret",
        "AWS_SECRET_ACCESS_KEY": "aws",
        "GITLAB_TOKEN": "glpat",
    }

    session = start.session_environment(layout, environment)

    assert not {"INFERENCE_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITLAB_TOKEN"} & set(session)
    assert session["CODEX_HOME"] == str(layout.codex_home)
    assert (session["HOME"], session["TMPDIR"]) == (str(layout.home), str(layout.scratch))
    assert session["PATH"].split(":")[0] == str(layout.tools) and session["TERM"] == "xterm"
    assert session["UV_OFFLINE"] == "1"


def test_the_printed_command_is_the_same_launch(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path / "my run")
    command = start.session_command(resume=True)

    line = start.printable_command(layout, {"CODEX_HOME": str(layout.codex_home)}, command)

    assert line.startswith(f"cd '{layout.output}' && env -i CODEX_HOME=")
    assert line.endswith("resume --last") and str(start.codex_binary()) in line


def _harness_config(tmp_path: Path, port: int) -> RunLayout:
    layout = RunLayout.at(tmp_path)
    layout.evaluator.mkdir(parents=True)
    layout.harness_token.write_text("right\n")
    layout.harness_config.write_text(
        HarnessConfig(
            output=layout.output,
            agents_root=layout.agents_root,
            state_root=layout.evaluator / "state",
            work_root=layout.evaluator / "work",
            splits={"train": SplitConfig(dataset_dir=layout.train_tasks, held_out=False)},
            port=port,
            token_file=layout.harness_token,
        ).model_dump_json()
    )
    return layout


@pytest.fixture
def endpoint() -> Iterator[int]:
    """A stand-in harness: 401 without the run's token, 406 (an MCP GET) with it."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the http.server API
            self.send_response(406 if self.headers.get("Authorization") == "Bearer right" else 401)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield int(server.server_address[1])
    server.shutdown()


def test_start_checks_the_harness_answers_with_the_runs_token(tmp_path: Path, endpoint: int) -> None:
    assert start.harness_problem(_harness_config(tmp_path / "ours", endpoint)) is None
    layout = _harness_config(tmp_path / "theirs", endpoint)
    layout.harness_token.write_text("wrong\n")
    assert "refused the run's token" in (start.harness_problem(layout) or "")
    closed = _harness_config(tmp_path / "closed", 1)
    assert "experimenter codex serve" in (start.harness_problem(closed, timeout=0.5) or "")


def test_login_is_checked_under_the_runs_codex_home(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path)
    layout.codex_home.mkdir(parents=True)

    problem = start.login_problem(layout)

    assert problem is not None and f"CODEX_HOME={layout.codex_home}" in problem
