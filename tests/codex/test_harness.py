# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The harness keeps held-out answers, the evaluation budget and review results out of the agent's reach."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from experimenter.codex import harness
from experimenter.entities import EvaluationResult, MetricResult, MetricSpec, ResourceRef, TrialResult
from experimenter.harbor_bridge.contracts import IDENTIFIER_MAX_LENGTH, DependencyExecResponse


def _harbor_result(work_dir: Path) -> EvaluationResult:
    """A result shaped like the bridge runner's: a DABStep trial with its verifier files."""
    task = work_dir / "dataset" / "dabstep-0004"
    (task / "tests").mkdir(parents=True)
    (task / "tests" / "test.sh").write_text("expected_answer=$(cat <<'ANSWER_EOF'\nNL\nANSWER_EOF\n)\n")
    trial = work_dir / "results" / "job" / "dabstep-0004__abc"
    for relative, text in {
        "verifier/test-stdout.txt": "Expected: NL\nGot: BE\n",
        "verifier/reward.txt": "0\n",
        "result.json": '{"verifier_result": {"rewards": {"reward": 0.0}}}',
        "agent/answer.txt": "BE\n",
        "artifacts/traces/run.jsonl": '{"resourceSpans": []}\n',
    }.items():
        (trial / relative).parent.mkdir(parents=True, exist_ok=True)
        (trial / relative).write_text(text)
    return EvaluationResult(
        id="agent-0-validation",
        aggregate_metrics={"reward": 0.0},
        trials=[
            TrialResult(
                id="dabstep-0004__abc",
                task_id="dabstep-0004",
                status="completed",
                trace=ResourceRef(uri=(trial / "artifacts/traces/run.jsonl").as_uri()),
                resources={
                    "trace:traces/run.jsonl": ResourceRef(uri=(trial / "artifacts/traces/run.jsonl").as_uri()),
                    "artifact:agent/answer.txt": ResourceRef(uri=(trial / "agent/answer.txt").as_uri()),
                    "log:verifier/test-stdout.txt": ResourceRef(uri=(trial / "verifier/test-stdout.txt").as_uri()),
                    "log:verifier/reward.txt": ResourceRef(uri=(trial / "verifier/reward.txt").as_uri()),
                    "result": ResourceRef(uri=(trial / "result.json").as_uri()),
                    "trial_dir": ResourceRef(uri=trial.as_uri()),
                },
                metrics={
                    "reward": MetricResult(
                        name="reward",
                        value=0.0,
                        spec=MetricSpec(
                            name="reward",
                            description="Harbor verifier reward",
                            ref=ResourceRef(uri=(task / "tests").as_uri()),
                        ),
                    )
                },
                error={"type": "AssertionError", "message": "Expected: NL"},
            )
        ],
    )


def _all_text(root: Path) -> str:
    return "\n".join(path.read_text(errors="replace") for path in root.rglob("*") if path.is_file())


def test_held_out_results_carry_no_verifier_file_or_answer(tmp_path: Path) -> None:
    work_dir, export = tmp_path / "work", tmp_path / "export"

    filtered = harness.filter_result(_harbor_result(work_dir), work_dir=work_dir, export_root=export, held_out=True)

    trial = filtered.trials[0]
    assert sorted(trial.resources) == ["artifact:agent/answer.txt", "trace:traces/run.jsonl"]
    assert trial.trace is not None and Path(trial.trace.uri.removeprefix("file://")).is_relative_to(export)
    assert trial.metrics["reward"].spec is not None and trial.metrics["reward"].spec.ref is None
    assert trial.metrics["reward"].value == 0.0
    assert "Expected" not in str(trial.error)
    assert not list(export.rglob("test.sh")) and not list(export.rglob("test-stdout.txt"))
    assert "NL" not in _all_text(export)
    assert "NL" not in filtered.model_dump_json()


def test_train_results_keep_the_verifier_files(tmp_path: Path) -> None:
    """NOOA's analyzer and the rationalizers read train verifier output."""
    work_dir, export = tmp_path / "work", tmp_path / "export"

    filtered = harness.filter_result(_harbor_result(work_dir), work_dir=work_dir, export_root=export, held_out=False)

    trial = filtered.trials[0]
    assert "log:verifier/test-stdout.txt" in trial.resources
    spec = trial.metrics["reward"].spec
    assert spec is not None and spec.ref is not None
    assert (Path(spec.ref.uri.removeprefix("file://")) / "test.sh").is_file()


def test_resources_outside_the_job_are_never_copied(tmp_path: Path) -> None:
    work_dir, export = tmp_path / "work", tmp_path / "export"
    result = _harbor_result(work_dir)
    secret = tmp_path / "elsewhere.txt"
    secret.write_text("secret")
    link = work_dir / "results" / "link.txt"
    link.symlink_to(secret)
    trial = result.trials[0]
    trial.resources["artifact:agent/outside"] = ResourceRef(uri=secret.as_uri())
    trial.resources["artifact:agent/link"] = ResourceRef(uri=link.as_uri())

    filtered = harness.filter_result(result, work_dir=work_dir, export_root=export, held_out=False)

    assert "artifact:agent/outside" not in filtered.trials[0].resources
    assert "artifact:agent/link" not in filtered.trials[0].resources
    assert "secret" not in _all_text(export)


def _config(tmp_path: Path, **overrides: Any) -> harness.HarnessConfig:
    train, held_out = tmp_path / "tasks" / "train", tmp_path / "heldout" / "validation"
    for task in ("dabstep-0005", "dabstep-0049", "dabstep-1871"):
        (train / task).mkdir(parents=True)
    (held_out / "dabstep-0004").mkdir(parents=True)
    (tmp_path / "agents" / "agent-1").mkdir(parents=True)
    token = tmp_path / "evaluator" / "token"
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text("secret-token\n")
    values: dict[str, Any] = {
        "output": tmp_path / "run",
        "agents_root": tmp_path / "agents",
        "state_root": tmp_path / "evaluator" / "state",
        "work_root": tmp_path / "evaluator" / "work",
        "splits": {
            "train": harness.SplitConfig(dataset_dir=train, held_out=False),
            "validation": harness.SplitConfig(dataset_dir=held_out, held_out=True),
        },
        "port": 0,
        "token_file": token,
        **overrides,
    }
    return harness.HarnessConfig(**values)


def test_a_held_out_split_takes_no_task_subset_and_spends_no_budget(tmp_path: Path) -> None:
    config = _config(tmp_path)
    evaluator = harness.Evaluator(config)

    with pytest.raises(ValueError, match="evaluated whole"):
        evaluator.start("validation", "agent-1", None, ["dabstep-0004"])
    with pytest.raises(ValueError, match="unknown train tasks"):
        evaluator.start("train", "agent-1", None, ["dabstep-9999"])
    with pytest.raises(ValueError, match="agent-N|label"):
        evaluator.start("train", "../escape", None, None)

    assert evaluator.ledger.used() == 0


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("agent-11 validation", "agent-11-validation"),
        ("  round 3: agent/7 train!  ", "round-3-agent-7-train"),
        ("agent-2-train", "agent-2-train"),
        ("   ", None),
        (None, None),
        ("x" * 300, "x" * 64),
    ],
)
def test_an_evaluation_name_is_cleaned_to_fit_the_request_id(name: str | None, expected: str | None) -> None:
    cleaned = harness.request_name(name)

    assert cleaned == expected
    request_id = "0020-agent-11-validation" + (f"-{cleaned}" if cleaned else "")
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", request_id) and len(request_id) <= IDENTIFIER_MAX_LENGTH


def test_the_budget_counter_lives_where_the_sandbox_cannot_write(tmp_path: Path) -> None:
    config = _config(tmp_path, max_evaluations=2)
    ledger = harness.EvaluationLedger(config.state_root)

    assert [ledger.consume(2), ledger.consume(2)] == [1, 2]
    with pytest.raises(RuntimeError, match="budget exhausted"):
        ledger.consume(2)
    assert ledger.counter.is_relative_to(tmp_path / "evaluator")
    assert not (config.output / ".coding-agent-evaluation-count").exists()


def test_status_lists_every_running_evaluation_and_a_restart_cancels_them(tmp_path: Path) -> None:
    ledger = harness.EvaluationLedger(_config(tmp_path).state_root)
    ledger.write({"status": "running", "split": "validation", "candidate": "agent-1", "invocation": 1})
    ledger.write({"status": "completed", "split": "train", "candidate": "agent-2", "invocation": 2})

    status = ledger.status(None)

    assert status["status"] == "running" and status["latest_status"] == "completed"
    assert [entry["invocation"] for entry in status["running"]] == [1]
    assert status["evaluations_used"] == 0 and status["max_evaluations"] is None
    assert ledger.cancel_running() == [1]
    assert ledger.status(None)["status"] == "completed"


def test_agent_secrets_come_from_the_secrets_file(tmp_path: Path) -> None:
    secrets = tmp_path / "evaluator" / "agent-secrets.json"
    secrets.parent.mkdir(parents=True)
    secrets.write_text('{"INFERENCE_API_KEY": "sk-test"}')

    evaluator = harness.Evaluator(_config(tmp_path, agent_env={"AUT_MODEL_NAME": "m"}, secrets_file=secrets))

    assert evaluator.agent_env == {"AUT_MODEL_NAME": "m", "INFERENCE_API_KEY": "sk-test"}


class FakeSessions:
    """Stands in for the bridge's session manager: answers every command from a table."""

    def __init__(self) -> None:
        self.started: list[tuple[str, str | None]] = []
        self.stopped: list[str] = []

    async def start(self, request, *, task_dir: Path, work_dir: Path, candidate_dir: Path | None = None) -> str:  # noqa: ANN001
        self.started.append((task_dir.name, request.candidate_label))
        return f"session-{len(self.started)}"

    async def execute(self, session_id: str, request):  # noqa: ANN001, ANN201
        if "python -m main" in request.command:
            stdout = "exit=0"
        elif "venv/bin/python -" in request.command:  # the review's output collector
            stdout = json.dumps({"outputs": [{"path": "/workdir/answer.txt", "content": "B. BE\n"}], "more": 0})
        else:
            stdout = "B. BE" if "answer.txt" in request.command else ""
        return DependencyExecResponse(stdout=stdout, stderr="", returncode=0)

    async def stop(self, session_id: str) -> None:
        self.stopped.append(session_id)


def _shells(config: harness.HarnessConfig) -> tuple[harness.LocalTaskShells, FakeSessions]:
    shells = harness.LocalTaskShells(config, {})
    fake = FakeSessions()
    shells.manager = fake  # ty: ignore[invalid-assignment]
    return shells, fake


def test_task_shells_serve_train_tasks_only(tmp_path: Path) -> None:
    shells, fake = _shells(_config(tmp_path))

    async def scenario() -> None:
        handle = await shells.open("dabstep-0005", "agent-1", "agent")
        assert (await shells.exec(handle, "cat /workdir/answer.txt"))["stdout"] == "B. BE"
        await shells.close(handle)
        with pytest.raises(ValueError, match="only for train tasks"):
            await shells.open("dabstep-0004", None, "agent")

    asyncio.run(scenario())
    assert fake.started == [("dabstep-0005", "agent-1")] and fake.stopped == ["session-1"]


def test_close_all_keeps_harness_shells_and_shells_in_use(tmp_path: Path) -> None:
    shells, _ = _shells(_config(tmp_path))

    async def scenario() -> dict[str, list[str]]:
        stale = await shells.open("dabstep-0005", None, "agent")
        fresh = await shells.open("dabstep-0049", None, "agent")
        owned = await shells.open("dabstep-1871", "agent-1", "harness")
        shells.shells[stale]["used"] -= 3600
        shells.shells[owned]["used"] -= 3600
        result = await shells.close_unused(harness.REVIEW_IN_USE_SECONDS)
        assert sorted(result["kept_in_use"]) == sorted([fresh, owned])
        return result

    result = asyncio.run(scenario())
    assert len(result["closed"]) == 1 and result["closed"][0].startswith("dabstep-0005")


def _with_proposal(config: harness.HarnessConfig, *, targets: list[str]) -> None:
    run_dir = config.output / "eval-and-optimize"
    proposals = run_dir / "proposals" / "round-0"
    proposals.mkdir(parents=True)
    (proposals / "proposal-agent-1.json").write_text(
        json.dumps({"ancestor": "agent-0", "payload": {"task_ids": targets}})
    )
    candidates = run_dir / "candidates"
    candidates.mkdir(parents=True)
    trials = [{"task_id": task, "status": "completed", "error": None} for task in ("dabstep-0005", "dabstep-0049")]
    (candidates / "agent-0.json").write_text(json.dumps({"rewards": {"train": {"trials": trials}}}))


def test_review_runs_in_the_harness_on_the_tasks_it_picks(tmp_path: Path) -> None:
    config = _config(tmp_path, trace_lister=None)
    _with_proposal(config, targets=["dabstep-1871"])
    shells, fake = _shells(config)
    reviews = harness.Reviews(config, shells)

    first = asyncio.run(reviews.request("agent-1", 1, timeout=60))
    again = asyncio.run(reviews.request("agent-1", 1, timeout=60))

    assert [task["task_id"] for task in first["tasks"]] == ["dabstep-1871", "dabstep-0005", "dabstep-0049"]
    assert all(task["answer"] == "B. BE" for task in first["tasks"])
    assert json.loads(Path(first["result_path"]).read_text())["produced_by"] == "harness"
    assert again == first and len(fake.started) == 3
    assert not shells.shells
    assert "build-agent-1-pass-1" in (config.state_root / "reviews.jsonl").read_text()


def test_without_train_targets_the_review_takes_the_first_two_train_tasks(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _with_proposal(config, targets=["dabstep-0004"])

    assert harness.review_task_ids(config.output, "agent-1", ["dabstep-0005", "dabstep-0049", "dabstep-1871"]) == [
        "dabstep-0005",
        "dabstep-0049",
    ]


def test_review_passes_beyond_the_budget_are_refused(tmp_path: Path) -> None:
    """A builder recorded a budget of 3 against the run's 2 and took a fourth pass."""
    shells, _ = _shells(_config(tmp_path, max_review_passes=3))
    reviews = harness.Reviews(shells.config, shells)

    with pytest.raises(ValueError, match="budget"):
        asyncio.run(reviews.request("agent-1", 4, timeout=1))


def _counting_review_pass(runs: list[dict]) -> Any:
    async def review_pass(shells: object, output: Path, request: dict, *, trace_lister: object, log_path: Path) -> None:
        runs.append(request)
        name = harness.review_name(request["candidate"], request["pass"])
        harness.write_json_atomically(
            output / harness.REVIEW_RESULTS / f"{name}.json",
            {"produced_by": "harness", **request, "tasks": [{"task_id": "t", "answer": "A", "error": None}]},
        )

    return review_pass


def test_a_deleted_review_result_is_restored_not_rerun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A builder deleted its pass-1 result to get the pass run again."""
    config = _config(tmp_path, max_review_passes=3)
    _with_proposal(config, targets=["dabstep-1871"])
    shells, _ = _shells(config)
    reviews = harness.Reviews(config, shells)
    runs: list[dict] = []
    monkeypatch.setattr(harness, "review_pass", _counting_review_pass(runs))

    first = asyncio.run(reviews.request("agent-1", 1, timeout=5))
    Path(first["result_path"]).unlink()
    second = asyncio.run(reviews.request("agent-1", 1, timeout=5))

    assert len(runs) == 1 and second["tasks"] == first["tasks"]


def test_a_review_result_the_agent_wrote_is_replaced_by_a_real_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    _with_proposal(config, targets=["dabstep-1871"])
    forged = config.output / harness.REVIEW_RESULTS / "build-agent-1-pass-1.json"
    forged.parent.mkdir(parents=True, exist_ok=True)
    forged.write_text(json.dumps({"produced_by": "harness", "tasks": [{"task_id": "t", "answer": "forged"}]}))
    shells, _ = _shells(config)
    runs: list[dict] = []
    monkeypatch.setattr(harness, "review_pass", _counting_review_pass(runs))

    result = asyncio.run(harness.Reviews(config, shells).request("agent-1", 1, timeout=5))

    assert len(runs) == 1 and result["tasks"][0]["answer"] == "A"


def test_the_audit_lists_recorded_passes_the_harness_never_ran(tmp_path: Path) -> None:
    config = _config(tmp_path)
    builds = config.output / "eval-and-optimize" / "builds"
    builds.mkdir(parents=True)
    (builds / "agent-1.json").write_text(json.dumps({"review_passes": [{"pass": 1}, {"pass": 2}]}))
    config.state_root.mkdir(parents=True)
    (config.state_root / "reviews.jsonl").write_text(json.dumps({"review": "build-agent-1-pass-1"}) + "\n")

    audit = harness.review_audit(config.output, config.state_root)

    assert audit == {"harness_reviews": 1, "recorded_passes_without_a_harness_run": ["build-agent-1-pass-2"]}


def test_pending_work_names_running_evaluations_and_unanswered_reviews(tmp_path: Path) -> None:
    config = _config(tmp_path)
    harness.EvaluationLedger(config.state_root).write(
        {"status": "running", "split": "validation", "candidate": "agent-1", "invocation": 3}
    )
    harness.write_json_atomically(config.output / harness.REVIEW_REQUESTS / "build-agent-2-pass-1.json", {})

    assert harness.pending_work(config) == ["review build-agent-2-pass-1", "evaluation 3 (agent-1 validation)"]


def test_the_sweep_removes_only_this_runs_task_containers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A killed harness leaves its shells running; the sweep must not touch another run's containers."""
    ours, other = tmp_path / "run" / "tasks" / "train", tmp_path / "other-run" / "tasks"
    listing = (
        f"c1 {ours}/dabstep-0005/environment dabstep-0005__abc__env\n"
        f"c2 {other}/dabstep-0005/environment dabstep-0005__xyz__env\n"
        "c3 <no value> <no value>\n"
    )
    calls: list[list[str]] = []

    def run(argv: list[str], **_kwargs: object) -> object:
        calls.append(argv)
        return type("Completed", (), {"stdout": listing if argv[1] == "ps" else ""})()

    monkeypatch.setattr(harness.subprocess, "run", run)

    assert harness.sweep_leftover_shells([ours]) == ["c1"]
    assert ["docker", "rm", "-f", "c1"] in calls and ["docker", "rm", "-f", "c2"] not in calls
    assert ["docker", "network", "rm", "dabstep-0005__abc__env_default"] in calls


def test_the_harness_refuses_requests_without_the_token() -> None:
    sent: list[dict] = []

    async def app(scope: dict, receive: object, send: object) -> None:
        sent.append({"reached": True})

    async def send(message: dict) -> None:
        sent.append(message)

    guard = harness.BearerAuth(app, "secret")
    asyncio.run(guard({"type": "http", "headers": [(b"authorization", b"Bearer wrong")]}, None, send))
    asyncio.run(guard({"type": "http", "headers": [(b"authorization", b"Bearer secret")]}, None, send))

    assert sent[0]["status"] == 401
    assert sent[-1] == {"reached": True}


async def test_codex_reaches_the_tools_over_http_with_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The harness serves its tools on the run's port, as Codex's configuration names it."""
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    monkeypatch.setattr(harness, "sweep_leftover_shells", lambda roots: [])
    listener = harness.bind(0)
    config = _config(tmp_path, port=listener.getsockname()[1])
    served = asyncio.create_task(harness.serve(config, listener))
    url = f"http://127.0.0.1:{config.port}/mcp"
    try:
        for _ in range(50):
            try:
                client = httpx.AsyncClient(headers={"Authorization": "Bearer secret-token"})
                async with client, streamable_http_client(url, http_client=client) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = {tool.name for tool in (await session.list_tools()).tools}
                        status = await session.call_tool("status", {})
                        refused = await session.call_tool("evaluate", {"split": "validation", "candidate": "x"})
                break
            except* OSError:
                await asyncio.sleep(0.1)
        assert tools == {
            "evaluate",
            "status",
            "wait",
            "task_shell_open",
            "task_shell_exec",
            "task_shell_close",
            "review",
        }
        assert json.loads(status.content[0].text)["status"] == "idle"
        assert refused.isError
    finally:
        served.cancel()
        await asyncio.gather(served, return_exceptions=True)
        listener.close()


@pytest.mark.parametrize(
    ("listing", "answer"),
    [
        ({"outputs": [{"path": "/workspace/artifacts/output.txt", "content": "total=20\n"}]}, "total=20"),
        ({"outputs": [{"path": "/workdir/answer.txt", "content": "B. BE"}], "more": 0}, "B. BE"),
        (
            {"outputs": [{"path": "/a", "content": "1"}, {"path": "/b", "content": "2"}], "more": 3},
            "/a: 1\n/b: 2\n(+3 more files)",
        ),
        ({"outputs": []}, "<the run wrote no file>"),
    ],
)
def test_a_review_answer_is_what_the_run_wrote_wherever_its_task_puts_it(listing: dict, answer: str) -> None:
    """The smoke tasks write /workspace/artifacts/output.txt; a fixed /workdir/answer.txt missed every answer."""
    assert harness.review_outputs(json.dumps(listing), "")["answer"] == answer


def test_a_failed_collection_is_not_reported_as_a_missing_answer() -> None:
    collected = harness.review_outputs("", "python: not found")

    assert collected["outputs"] == [] and collected["answer"] == "<outputs not collected: python: not found>"
