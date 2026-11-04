# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The unattended driver runs one confined Codex thread to a terminal Goal, resuming it once if the harness is busy."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from experimenter.codex import headless
from experimenter.codex.harness import EvaluationLedger, HarnessConfig, SplitConfig
from experimenter.codex.layout import RunLayout

# A stand-in for `codex app-server`: answers the handshake and plays back a scripted thread.
FAKE_APP_SERVER = """
import json, sys
script = json.loads(sys.argv[1])
def send(message): print(json.dumps(message), flush=True)
turns = 0
pending_status = None
def complete_turn(status):
    if status is not None:
        send({"method": "thread/goal/updated", "params": {"threadId": "t1", "goal": {"status": status}}})
    send({"method": "turn/completed", "params": {"threadId": "t1", "turn": {"status": "completed"}}})
for line in sys.stdin:
    message = json.loads(line)
    method, identifier = message.get("method"), message.get("id")
    if method == "initialize":
        send({"id": identifier, "result": {}})
    elif method == "thread/start":
        assert "sandbox" not in message["params"], "the driver must not override the sandbox"
        assert message["params"]["approvalPolicy"] == "never"
        send({"id": identifier, "result": {"thread": {"id": "t1"}, "sandbox": script["sandbox"]}})
    elif method == "turn/start":
        send({"id": identifier, "result": {}})
        status = script["goals"][turns]
        turns += 1
        with open(script["prompts"], "a") as prompts:
            prompts.write(json.dumps(message["params"]["input"][0]["text"]) + "\\n")
        if turns == 1:
            complete_turn(status)
        else:
            # The resumed turn completes after its activation request is handled.
            # This keeps request logging independent of subprocess scheduling.
            pending_status = status
    elif method == "thread/goal/set":
        with open(script["prompts"], "a") as prompts:
            prompts.write(json.dumps({"goal/set": message["params"]}) + "\\n")
        send({"id": identifier, "result": {}})
        if script.get("goal_set_applies", True):
            goal = {"status": message["params"]["status"]}
            send({"method": "thread/goal/updated", "params": {"threadId": "t1", "goal": goal}})
        complete_turn(pending_status)
"""

CONFINED = {"type": "workspaceWrite", "networkAccess": False}


def _run(
    tmp_path: Path,
    *,
    goals: list[str | None],
    sandbox: dict,
    on_terminal: Any = None,
    goal_set_applies: bool = True,
) -> tuple[str, str]:
    script = {
        "goals": goals,
        "sandbox": sandbox,
        "prompts": str(tmp_path / "prompts.jsonl"),
        "goal_set_applies": goal_set_applies,
    }
    return headless.run_app_server(
        [sys.executable, "-c", FAKE_APP_SERVER, json.dumps(script)],
        cwd=tmp_path,
        environment={"PATH": "/usr/bin:/bin"},
        prompt="run the loop",
        timeout=30,
        log_path=tmp_path / "logs" / "app-server.jsonl",
        on_terminal=on_terminal,
        progress=lambda message: None,
    )


def _prompts(tmp_path: Path) -> list[str]:
    return [json.loads(line) for line in (tmp_path / "prompts.jsonl").read_text().splitlines()]


def test_the_driver_returns_when_the_goal_completes(tmp_path: Path) -> None:
    assert _run(tmp_path, goals=["complete"], sandbox=CONFINED) == ("complete", "t1")
    assert _prompts(tmp_path) == ["run the loop"]
    assert (tmp_path / "logs" / "app-server.jsonl").read_text().count("thread/goal/updated") == 1


@pytest.mark.parametrize(
    "sandbox", [{"type": "dangerFullAccess"}, {"type": "workspaceWrite", "networkAccess": True}, None]
)
def test_an_unconfined_thread_is_refused_before_its_first_turn(tmp_path: Path, sandbox: Any) -> None:
    with pytest.raises(headless.HeadlessError, match="not confined|network access"):
        _run(tmp_path, goals=["complete"], sandbox=sandbox)
    assert not (tmp_path / "prompts.jsonl").exists()


def test_a_turn_without_a_goal_fails(tmp_path: Path) -> None:
    with pytest.raises(headless.HeadlessError, match="without creating the required Goal"):
        _run(tmp_path, goals=[None], sandbox=CONFINED)


def test_a_blocked_goal_is_resumed_when_the_resumer_says_so(tmp_path: Path) -> None:
    decisions: list[str] = []

    def resume(status: str) -> str | None:
        decisions.append(status)
        return "the review finished; continue" if len(decisions) == 1 else None

    assert _run(tmp_path, goals=["blocked", "complete"], sandbox=CONFINED, on_terminal=resume) == ("complete", "t1")
    assert decisions == ["blocked", "complete"]
    assert _prompts(tmp_path) == [
        "run the loop",
        "the review finished; continue",
        {"goal/set": {"threadId": "t1", "status": "active"}},
    ]


def test_a_resumed_turn_that_leaves_the_goal_alone_still_reaches_the_resumer(tmp_path: Path) -> None:
    # Codex cannot reactivate its own Goal; if the driver's activation does not take, the
    # resumed turn ends with the Goal still blocked, and the driver must not wait forever.
    decisions: list[str] = []

    def resume(status: str) -> str | None:
        decisions.append(status)
        return "continue" if len(decisions) == 1 else None

    result = _run(tmp_path, goals=["blocked", None], sandbox=CONFINED, on_terminal=resume, goal_set_applies=False)

    assert result == ("blocked", "t1")
    assert decisions == ["blocked", "blocked"]


def _config(tmp_path: Path) -> HarnessConfig:
    return HarnessConfig(
        output=tmp_path / "run",
        agents_root=tmp_path / "agents",
        state_root=tmp_path / "state",
        work_root=tmp_path / "work",
        splits={"train": SplitConfig(dataset_dir=tmp_path, held_out=False)},
        port=0,
        token_file=tmp_path / "token",
    )


def test_harness_resume_waits_for_pending_work_and_then_hands_the_thread_back(tmp_path: Path) -> None:
    config = _config(tmp_path)
    ledger = EvaluationLedger(config.state_root)
    ledger.write({"status": "running", "split": "validation", "candidate": "agent-1", "invocation": 1})
    resumer = headless.HarnessResume(config, max_wait=5, poll=0.05)

    assert resumer("complete") is None  # only blocked or paused goals are resumed

    import threading

    finish = threading.Timer(
        0.2,
        lambda: ledger.write({"status": "completed", "split": "validation", "candidate": "agent-1", "invocation": 1}),
    )
    finish.start()
    message = resumer("blocked")
    finish.join()

    assert message is not None and "evaluation 1 (agent-1 validation)" in message and "have now finished" in message
    assert resumer("blocked") is None  # nothing pending any more


def test_the_prompt_names_the_installed_skill_and_the_loop_inputs(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path)
    prompt = headless.initial_prompt(layout)

    assert str(layout.skills / "experimenter-codex" / "SKILL.md") in prompt and str(layout.loop_inputs) in prompt


def test_an_unattended_run_refuses_approvals_it_cannot_give(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path)
    layout.create()
    config = {"codex": {"approval_policy": "on-request"}}
    layout.prepared.write_text(json.dumps({"schema_version": 1, "config": config}))

    with pytest.raises(headless.PrepareError, match="approval_policy: never"):
        headless.run(layout)
