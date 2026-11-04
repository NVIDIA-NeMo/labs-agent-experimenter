# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from doubles import FakeBackend, make_context

from benchmarks import runner
from experimenter.coding_agent.control import codex_app_server_usage, codex_app_server_usage_event
from experimenter.entities import EvaluationResult, ExperimentRun, TokenObservation, TrialResult
from experimenter.experimenter.context import ExperimentContext
from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend
from experimenter.experimenter.strategies.autosaddler import (
    AutosaddlerStrategy,
    autosaddler_session_usage,
)
from experimenter.experimenter.strategies.evolutionary import (
    EvolutionaryStrategy,
    optimizer_trace_usage,
)
from experimenter.experimenter.strategies.evolutionary import (
    trace_usage as optimizer_trace_usage_rows,
)
from experiments.token_usage import (
    aggregate,
    attach_usage,
    autosaddler_optimizer_usage,
    autosaddler_stage,
    canonical_usage,
    codex_usage,
    collect_usage,
    trace_usage,
    trial_usage,
    validate_usage,
)


def trace(prompt: int = 100) -> dict:
    return {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "trace",
                                "spanId": "call",
                                "name": "acompletion",
                                "attributes": [
                                    {"key": key, "value": {"intValue": str(value)}}
                                    for key, value in {
                                        "llm.token_count.prompt": prompt,
                                        "llm.token_count.completion": 10,
                                        "llm.token_count.prompt_details.cache_read": 50,
                                    }.items()
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }


def test_trace_copies_deduplicate_and_malformed_lines_reported(tmp_path: Path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text(json.dumps(trace()) + "\n{bad\n")
    second.write_text(json.dumps(trace()) + "\n")
    rows, errors = trace_usage([first, second])
    assert len(rows) == 1
    assert aggregate(rows)["total_tokens"] == 110
    assert errors == 1


def test_malformed_nooa_span_is_skipped_without_losing_valid_usage(tmp_path: Path) -> None:
    trace_dir = tmp_path / "experimenter-traces"
    trace_dir.mkdir()
    (trace_dir / "trace.jsonl").write_text(
        "\n".join([json.dumps({"resourceSpans": [None]}), json.dumps(trace())]) + "\n"
    )

    records = optimizer_trace_usage(trace_dir)

    assert len(records) == 1
    assert records[0].input_tokens == 100


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(None, id="non-object"),
        pytest.param({}, id="missing-resources"),
        pytest.param({"resourceSpans": [{"scopeSpans": "invalid"}]}, id="invalid-scopes"),
        pytest.param({"resourceSpans": [{"scopeSpans": [{"spans": "invalid"}]}]}, id="invalid-spans"),
        pytest.param(
            {"resourceSpans": [{"scopeSpans": [{"spans": [{"attributes": "invalid"}]}]}]},
            id="invalid-attributes",
        ),
    ],
)
def test_malformed_nooa_journal_shapes_are_counted(tmp_path: Path, payload: Any) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(payload) + "\n")

    rows, failures = optimizer_trace_usage_rows([path])

    assert rows == []
    assert failures == 1


def test_nooa_journal_ignores_non_llm_and_invalid_identity(tmp_path: Path) -> None:
    unrelated = trace()
    unrelated["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"] = "other"
    missing_id = trace()
    missing_id["resourceSpans"][0]["scopeSpans"][0]["spans"][0].pop("spanId")
    invalid_attr = trace()
    invalid_attr["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"].append(None)
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in (unrelated, missing_id, invalid_attr)) + "\n")

    rows, failures = optimizer_trace_usage_rows([path])

    assert len(rows) == 1
    assert failures == 2


def test_nooa_trace_keeps_first_conflicting_copy_and_rejects_invalid_cache(tmp_path: Path) -> None:
    first = trace(prompt=100)
    second = trace(prompt=200)
    trace_dir = tmp_path / "experimenter-traces"
    trace_dir.mkdir()
    (trace_dir / "trace.jsonl").write_text("\n".join(json.dumps(item) for item in (first, second)) + "\n")

    rows, failures = optimizer_trace_usage_rows(list(trace_dir.glob("*.jsonl")))
    assert failures == 1
    assert rows[0]["input_tokens"] == 100

    cache = first["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"][2]
    cache["value"]["intValue"] = "150"
    (trace_dir / "trace.jsonl").write_text(json.dumps(first) + "\n")
    assert optimizer_trace_usage(trace_dir)[0].cache_tokens is None


def test_nooa_trace_usage_has_stable_execution_identity(tmp_path: Path) -> None:
    trace_dir = tmp_path / "experimenter-traces"
    trace_dir.mkdir()
    (trace_dir / "first.jsonl").write_text(json.dumps(trace()) + "\n")
    (trace_dir / "copy.jsonl").write_text(json.dumps(trace()) + "\n")

    records = optimizer_trace_usage(trace_dir)

    assert len(records) == 1
    assert records[0].id == "nooa:trace:call"
    assert (records[0].input_tokens, records[0].cache_tokens, records[0].output_tokens) == (100, 50, 10)


@pytest.mark.asyncio
async def test_evolutionary_strategy_reports_nooa_usage_through_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend()
    run = await backend.create_run(run=ExperimentRun(id="run-1", strategy="evolutionary", agent="agent"))
    context = make_context(root=tmp_path, backend=backend, run=run)
    trace_dir = tmp_path / "experimenter-traces"
    trace_dir.mkdir()
    (trace_dir / "trace.jsonl").write_text(json.dumps(trace()) + "\n")
    monkeypatch.setattr("experimenter.experimenter.strategies.evolutionary.flush_traces", lambda: None)

    await EvolutionaryStrategy(working_dir=tmp_path)._record_trace_usage(context)

    assert run.usage.input_tokens == 100
    assert run.usage.models["Unknown model"]["output_tokens"] == 10


def test_canonical_usage_preserves_unknown_zero_and_multistep():
    assert canonical_usage({})["total_tokens"] is None
    assert canonical_usage({"agent_result": {"n_input_tokens": 0, "n_output_tokens": 0}})["total_tokens"] == 0
    assert (
        canonical_usage(
            {
                "step_results": [
                    {"agent_result": {"n_input_tokens": 20, "n_output_tokens": 4}},
                    {"agent_result": {"n_input_tokens": 10, "n_output_tokens": 3}},
                ]
            }
        )["total_tokens"]
        == 37
    )
    assert aggregate([{"input_tokens": True, "output_tokens": -1}])["total_tokens"] is None


def test_codex_usage_uses_latest_cumulative_snapshot_per_thread(tmp_path: Path) -> None:
    events = [
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": thread,
                "tokenUsage": {
                    "total": {
                        "inputTokens": input_tokens,
                        "outputTokens": 10,
                        "cachedInputTokens": 40,
                        "reasoningOutputTokens": 4,
                    }
                },
            },
        }
        for thread, input_tokens in [("first", 100), ("first", 200), ("second", 100)]
    ]
    log = tmp_path / "codex.jsonl"
    log.write_text("[]\n" + "\n".join(json.dumps(event) for event in events))
    usage, errors = codex_usage(log)
    assert errors == 0
    assert usage is not None
    assert usage["input_tokens"] == 300
    assert usage["output_tokens"] == 20
    assert usage["cache_tokens"] == 80
    assert usage["total_tokens"] == 320
    assert usage["source"] == "codex app-server JSONL"


@pytest.mark.parametrize(
    "params",
    [None, {}, {"threadId": "", "tokenUsage": {"total": {}}}, {"threadId": "x", "tokenUsage": None}],
    ids=["missing-params", "missing-thread", "empty-thread", "missing-counts"],
)
def test_codex_usage_reports_invalid_app_server_snapshot(tmp_path: Path, params: object) -> None:
    log = tmp_path / "codex.jsonl"
    log.write_text(json.dumps({"method": "thread/tokenUsage/updated", "params": params}))
    assert codex_usage(log) == (None, 1)


def test_codex_usage_aggregates_completed_turns(tmp_path: Path):
    log = tmp_path / "codex.jsonl"
    log.write_text(
        "not-json\n"
        + json.dumps(
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 40,
                    "output_tokens": 10,
                    "reasoning_output_tokens": 4,
                },
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 50,
                    "cache_read_input_tokens": 20,
                    "output_tokens": 5,
                    "reasoning_output_tokens": 3,
                },
            }
        )
        + "\n"
    )
    usage, errors = codex_usage(log)

    assert errors == 1
    assert usage is not None
    assert usage["input_tokens"] == 150
    assert usage["output_tokens"] == 15
    assert usage["cache_tokens"] == 60
    assert usage["reasoning_tokens"] == 7
    assert usage["total_tokens"] == 165
    assert usage["calls"] == {"observed": 2, "covered": 2}


def test_experiment_context_supports_control_without_evaluator(tmp_path: Path) -> None:
    backend = FakeBackend()
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent")
    context = ExperimentContext(backend=backend, run=run, root=tmp_path, agent_dir=tmp_path)

    assert context.datasets == {}
    with pytest.raises(RuntimeError, match="no outcome evaluator"):
        _ = context.outcome_evaluator
    with pytest.raises(ValueError, match="supplied together"):
        ExperimentContext(
            backend=backend,
            run=run,
            root=tmp_path,
            agent_dir=tmp_path,
            datasets={},
        )


@pytest.mark.asyncio
async def test_context_usage_is_run_owned_durable_and_idempotent(tmp_path: Path) -> None:
    backend = LocalExperimenterBackend(path=tmp_path)
    run = await backend.create_run(run=ExperimentRun(id="run-1", strategy="evolutionary", agent="agent"))
    context = make_context(root=tmp_path, backend=backend, run=run)
    row = TokenObservation(
        id="session-1",
        model="model",
        input_tokens=100,
        cache_tokens=40,
        output_tokens=10,
        reasoning_tokens=4,
        source="Codex",
    )
    await context.record_usage([])
    assert run.usage.input_tokens is None
    await context.record_usage([row])
    await context.record_usage([row])
    assert (
        ExperimentRun.model_validate_json((tmp_path / "eval-and-optimize/run.json").read_text()).usage.input_tokens
        == 100
    )
    updated = row.model_copy(update={"output_tokens": 11, "reasoning_tokens": 5})
    await context.record_usage([updated])
    saved = ExperimentRun.model_validate_json((tmp_path / "eval-and-optimize/run.json").read_text()).usage
    assert (saved.input_tokens, saved.cache_tokens, saved.output_tokens) == (100, 40, 11)
    assert saved.models["model"]["output_tokens"] == 11
    assert saved.reasoning_tokens == 5
    with pytest.raises(ValueError, match="Cached input"):
        TokenObservation(id="invalid", model="model", input_tokens=1, cache_tokens=2, source="Codex")


@pytest.mark.asyncio
async def test_context_usage_adds_sources_and_models_without_replaying(tmp_path: Path) -> None:
    backend = LocalExperimenterBackend(path=tmp_path)
    run = await backend.create_run(run=ExperimentRun(id="run-1", strategy="evolutionary", agent="agent"))
    context = make_context(root=tmp_path, backend=backend, run=run)
    first = TokenObservation(id="session-1", model="model-a", input_tokens=10, output_tokens=2, source="Codex")
    second = TokenObservation(id="session-2", model="model-a", input_tokens=5, output_tokens=1, source="Codex")
    other = TokenObservation(id="span-1", model="model-b", input_tokens=7, output_tokens=0, source="Nooa")
    await context.record_usage([first])
    await context.record_usage([first, second, second])
    await context.record_usage([other])
    await context.record_usage([first])

    saved = ExperimentRun.model_validate_json((tmp_path / "eval-and-optimize/run.json").read_text())
    resumed = make_context(root=tmp_path, backend=backend, run=saved)
    await resumed.record_usage([first, second, other])

    assert saved.usage.input_tokens == 22
    assert saved.usage.output_tokens == 3
    assert saved.usage.cache_tokens is None
    assert saved.usage.models["model-a"]["input_tokens"] == 15
    assert saved.usage.models["model-b"]["output_tokens"] == 0
    assert len(saved.usage.models) == 2


def test_run_usage_ignores_cache_subtotals_that_exceed_known_input() -> None:
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent")
    usage = run.usage.with_observations(
        [
            TokenObservation(id="one", model="model", input_tokens=10, cache_tokens=10, source="Codex"),
            TokenObservation(id="two", model="model", cache_tokens=50, source="Codex"),
        ]
    )

    assert usage.input_tokens == 10
    assert usage.cache_tokens is None
    assert usage.models["model"].get("cache_tokens") is None

    usage = usage.with_observations([TokenObservation(id="other", model="model", cache_tokens=20, source="Nooa")])
    assert usage.input_tokens == 10
    assert usage.cache_tokens is None


@pytest.mark.asyncio
async def test_context_usage_retries_after_backend_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalExperimenterBackend(path=tmp_path)
    run = await backend.create_run(run=ExperimentRun(id="run-1", strategy="evolutionary", agent="agent"))
    context = make_context(root=tmp_path, backend=backend, run=run)
    row = TokenObservation(id="session-1", model="model", input_tokens=10, source="Codex")
    update_run = backend.update_run
    attempts = 0

    async def fail_once(*, run: ExperimentRun) -> ExperimentRun:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("write failed")
        return await update_run(run=run)

    monkeypatch.setattr(backend, "update_run", fail_once)

    with pytest.raises(OSError, match="write failed"):
        await context.record_usage([row])
    assert run.usage.input_tokens is None

    await context.record_usage([row])
    assert attempts == 2
    assert (
        ExperimentRun.model_validate_json((tmp_path / "eval-and-optimize/run.json").read_text()).usage.input_tokens
        == 10
    )


def test_autosaddler_sessions_are_normalized_once(tmp_path: Path) -> None:
    session_dir = tmp_path / "cycles" / "cycle-1"
    session_dir.mkdir(parents=True)
    (session_dir / "candidate_patch.json").write_text(
        json.dumps(
            {
                "session_type": "patch",
                "candidate_idx": 2,
                "model": "model",
                "usage": [
                    {
                        "input_tokens": 100,
                        "cached_input_tokens": 40,
                        "output_tokens": 10,
                        "reasoning_output_tokens": 4,
                    },
                    {
                        "input_tokens": 20,
                        "cached_input_tokens": 5,
                        "output_tokens": 3,
                        "reasoning_output_tokens": 0,
                    },
                ],
            }
        )
    )
    (session_dir / "candidate.json").write_text(json.dumps({"unrelated": True}))
    (session_dir / "partial.json").write_text("{incomplete")
    records = autosaddler_session_usage(tmp_path)
    assert len(records) == 1
    assert not hasattr(records[0], "candidate")
    assert (records[0].input_tokens, records[0].cache_tokens, records[0].output_tokens) == (120, 45, 13)
    assert records[0].reasoning_tokens == 4


def test_autosaddler_observes_sessions_not_global_nooa_traces(tmp_path: Path) -> None:
    strategy = AutosaddlerStrategy(tmp_path)
    session_dir = strategy.run_dir / "cycles" / "cycle-1"
    session_dir.mkdir(parents=True)
    (session_dir / "patch.json").write_text(
        json.dumps({"session_type": "patch", "usage": [{"input_tokens": 7, "output_tokens": 2}]})
    )
    trace_dir = tmp_path / "experimenter-traces"
    trace_dir.mkdir()
    (trace_dir / "nooa.jsonl").write_text(json.dumps(trace(prompt=900)) + "\n")

    records = strategy._observed_usage()

    assert len(records) == 1
    assert records[0].input_tokens == 7


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param(
            [{"input_tokens": 10, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 2, "output_tokens": 3}],
            (16, 4, 3),
            id="claude",
        ),
        pytest.param(
            [{"input_tokens": 10, "cached_input_tokens": 4, "cache_read_input_tokens": 4, "output_tokens": 3}],
            (10, 4, 3),
            id="codex-cache-already-included",
        ),
        pytest.param(
            [{"promptTokens": 10, "completionTokens": 3}],
            (10, None, 3),
            id="copilot-camel-case",
        ),
        pytest.param(
            [{"prompt_tokens": 10, "completion_tokens": 3, "cache_read_tokens": 4}],
            (10, 4, 3),
            id="copilot-snake-case",
        ),
    ],
)
def test_autosaddler_normalizes_supported_sdk_usage(
    tmp_path: Path, usage: list[dict[str, int]], expected: tuple[int, int | None, int]
) -> None:
    session_dir = tmp_path / "cycles" / "cycle-1"
    session_dir.mkdir(parents=True)
    (session_dir / "patch.json").write_text(json.dumps({"session_type": "patch", "model": "model", "usage": usage}))

    records = autosaddler_session_usage(tmp_path)

    assert len(records) == 1
    assert (records[0].input_tokens, records[0].cache_tokens, records[0].output_tokens) == expected


def test_codex_app_server_uses_latest_cumulative_total(tmp_path: Path) -> None:
    log = tmp_path / "codex.jsonl"
    events = [
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": "one",
                "tokenUsage": {
                    "total": {
                        "inputTokens": 100,
                        "cachedInputTokens": 20,
                        "outputTokens": 5,
                    }
                },
            },
        },
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": "one",
                "tokenUsage": {
                    "total": {
                        "inputTokens": 200,
                        "cachedInputTokens": 80,
                        "outputTokens": 10,
                    }
                },
            },
        },
    ]
    log.write_text(
        "bad json\n" + json.dumps({"method": "other"}) + "\n" + "\n".join(json.dumps(event) for event in events) + "\n"
    )
    records = codex_app_server_usage(log, "model")
    assert len(records) == 1
    assert (records[0].input_tokens, records[0].cache_tokens, records[0].output_tokens) == (200, 80, 10)


@pytest.mark.parametrize(
    "event",
    [
        None,
        {"method": "other"},
        {"method": "thread/tokenUsage/updated", "params": "invalid"},
        {"method": "thread/tokenUsage/updated", "params": {"threadId": "one", "tokenUsage": "invalid"}},
        {"method": "thread/tokenUsage/updated", "params": {"threadId": 1, "tokenUsage": {"total": {}}}},
        {"method": "thread/tokenUsage/updated", "params": {"threadId": "one", "tokenUsage": {"total": []}}},
    ],
    ids=["null", "unrelated", "invalid-params", "invalid-usage", "invalid-thread", "invalid-total"],
)
def test_codex_app_server_ignores_unrelated_or_incomplete_events(event: Any) -> None:
    assert codex_app_server_usage_event(event, "model") is None


@pytest.mark.parametrize(
    "kind", ["coding-agent-control", "autosaddler", "experimenter"], ids=["control", "autosaddler", "evolutionary"]
)
def test_publish_reads_run_usage_without_strategy_parsing(tmp_path: Path, kind: str) -> None:
    iteration = tmp_path / "iterations/iteration-0001"
    live = iteration / "experiment/eval-and-optimize"
    live.mkdir(parents=True)
    (live / "run.json").write_text(
        json.dumps(
            {
                "id": "run",
                "usage": {
                    "models": {
                        "codex-model": {
                            "input_tokens": 100,
                            "cache_tokens": 40,
                            "output_tokens": 10,
                            "reasoning_tokens": 4,
                        }
                    }
                },
            }
        )
    )
    codex_log = iteration / "experiment/coding-agent/codex.jsonl"
    codex_log.parent.mkdir()
    codex_log.write_text(json.dumps({"method": "thread/tokenUsage/updated", "params": {"threadId": "other"}}) + "\n")
    outer = iteration / "experiment/experimenter-traces"
    outer.mkdir()
    (outer / "trace.jsonl").write_text(json.dumps(trace()) + "\n")
    phase = live / "autosaddler/cycles/cycle-1/candidate_patch.json"
    phase.parent.mkdir(parents=True)
    phase.write_text(
        json.dumps(
            {
                "session_type": "patch",
                "usage": [{"input_tokens": 999, "output_tokens": 99, "reasoning_output_tokens": 9}],
            }
        )
    )
    record = {
        "run": {"model": "agent-model"},
        "optimization": {"run_id": "run", "kind": kind, "candidates": []},
    }
    published = collect_usage(tmp_path, iteration, record)
    assert len(published["rows"]) == 1
    assert published["rows"][0]["total_tokens"] == 110
    assert published["rows"][0]["reasoning_tokens"] == 4
    assert published["rows"][0]["model"] == "codex-model"
    assert "candidate" not in published["rows"][0]
    invalid_usage = {"input_tokens": 100, "cache_tokens": 200, "output_tokens": 10}
    (live / "run.json").write_text(json.dumps({"id": "run", "usage": {"models": {"codex-model": invalid_usage}}}))
    with pytest.raises(ValueError, match="Cached input"):
        collect_usage(tmp_path, iteration, record)


def test_publish_keeps_per_model_optimizer_subtotals_without_candidate_attribution(tmp_path: Path) -> None:
    iteration = tmp_path / "iteration"
    live = iteration / "experiment/eval-and-optimize"
    live.mkdir(parents=True)
    (live / "run.json").write_text(
        json.dumps(
            {
                "id": "run",
                "usage": {
                    "input_tokens": 30,
                    "output_tokens": 5,
                    "models": {
                        "model-a": {"input_tokens": 10, "output_tokens": 2},
                        "model-b": {"input_tokens": 20, "output_tokens": 3},
                    },
                },
            }
        )
    )
    record = {"run": {"model": "agent-model"}, "optimization": {"run_id": "run", "candidates": []}}

    rows = collect_usage(tmp_path, iteration, record)["rows"]

    assert {row["model"]: row["total_tokens"] for row in rows} == {"model-a": 12, "model-b": 23}
    assert all("candidate" not in row and "generation" not in row for row in rows)


def test_trace_fallback_does_not_add_canonical_counts(tmp_path: Path):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"agent_result": {"n_input_tokens": 100, "n_output_tokens": None}}))
    traces = tmp_path / "artifacts/traces"
    traces.mkdir(parents=True)
    (traces / "trace.jsonl").write_text(json.dumps(trace()))
    usage = trial_usage(result)
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 10
    assert usage["total_tokens"] == 110
    assert usage["cache_tokens"] == 50


def test_autosaddler_optimizer_discovery_deduplicates_and_preserves_missing_usage(tmp_path: Path):
    direct = tmp_path / "direct/iter01_train/call_patch.json"
    duplicate = tmp_path / "bridge/iter01_train/call_patch.json"
    reflection = tmp_path / "direct/iter01_train/call_reflection.json"
    for path in (direct, duplicate, reflection):
        path.parent.mkdir(parents=True, exist_ok=True)
    patch = {
        "model": "gpt-test",
        "session_type": "patch",
        "iteration": 1,
        "candidate_idx": 2,
        "usage": [
            {
                "input_tokens": 100,
                "output_tokens": 10,
                "reasoning_output_tokens": 4,
                "cache_read_input_tokens": 40,
            },
            {
                "input_tokens": 50,
                "output_tokens": 5,
                "reasoning_output_tokens": 3,
                "cache_read_input_tokens": 20,
            },
        ],
    }
    direct.write_text(json.dumps(patch))
    duplicate.write_text(json.dumps(patch))
    reflection.write_text(json.dumps({"session_type": "reflection", "iteration": 1, "candidate_idx": 2, "usage": None}))

    rows, errors = autosaddler_optimizer_usage([direct, duplicate, reflection], "fallback")

    assert errors == 0
    assert len(rows) == 2
    by_phase = {row["optimizer_phase"]: row for row in rows}
    assert by_phase["patch"]["input_tokens"] == 150
    assert by_phase["patch"]["output_tokens"] == 15
    assert by_phase["patch"]["reasoning_tokens"] == 7
    assert by_phase["patch"]["cache_tokens"] == 60
    assert by_phase["patch"]["total_tokens"] == 165
    assert by_phase["patch"]["calls"] == {"observed": 2, "covered": 2}
    assert by_phase["reflection"]["input_tokens"] is None
    assert by_phase["reflection"]["total_tokens"] is None
    assert by_phase["reflection"]["calls"] == {"observed": 0, "covered": 0}


def test_autosaddler_stage_classification():
    assert autosaddler_stage("iter01_train_before_0001_aaaaaa") == "smoke/subset"
    assert autosaddler_stage("iter01_train_after_0001_aaaaaa") == "train"
    assert autosaddler_stage("iteration_01_validation_0002_bbbbbb") == "validation"
    assert autosaddler_stage("candidate-smoke-subset") == "smoke/subset"
    assert autosaddler_stage("unknown") == "unattributed evaluation"


def test_autosaddler_cycles_discover_unique_trials_across_bridge_exports(tmp_path: Path):
    iteration = tmp_path / "iterations/iteration-0001"
    direct = iteration / "experiment/eval-and-optimize"
    bridge = iteration / "experiment/openshell-live/eval-and-optimize"
    for live in (direct, bridge):
        live.mkdir(parents=True)
        (live / "run.json").write_text(json.dumps({"id": "run"}))
    record = {
        "run": {"model": "aut-model"},
        "optimization": {
            "run_id": "run",
            "kind": "autosaddler",
            "baseline": "seed",
            "winner": "agent-1",
            "models": {"smart": "optimizer-model"},
            "candidates": [{"id": "seed", "round": 0, "evaluations": {}}],
            "sources_sha256": {
                str((direct / "run.json").relative_to(tmp_path)): hashlib.sha256(
                    (direct / "run.json").read_bytes()
                ).hexdigest()
            },
        },
    }

    def write_trial(
        root: Path,
        cycle: str,
        identity: str | None,
        *,
        trial_name: str | None = None,
        attempt: int | None = None,
        usage: bool = True,
        with_trace: bool = False,
    ) -> None:
        trial = root / "autosaddler/cycles" / cycle / "run/harbor-jobs/job/task"
        trial.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"trial_name": trial_name or f"{identity}__trial"}
        if identity is not None:
            payload["id"] = identity
        if attempt is not None:
            payload["attempt"] = attempt
        if usage:
            payload["agent_result"] = {"n_input_tokens": 10, "n_output_tokens": 2, "n_cache_tokens": 4}
        (trial / "result.json").write_text(json.dumps(payload))
        if with_trace:
            traces = trial / "artifacts/agent/traces"
            traces.mkdir(parents=True)
            (traces / "trace.jsonl").write_text(json.dumps(trace(prompt=30)))

    write_trial(direct, "iter01_train_after_0001_aaaaaa", "train", usage=False)
    write_trial(bridge, "iter01_train_after_0001_aaaaaa", "train", usage=False, with_trace=True)
    write_trial(direct, "iteration_01_validation_0002_bbbbbb", "validation")
    write_trial(direct, "iteration_01_smoke_subset_0003_cccccc", "smoke")
    write_trial(direct, "iteration_01_validation_0004_dddddd", None, trial_name="repeated__trial", attempt=1)
    write_trial(direct, "iteration_01_validation_0005_eeeeee", None, trial_name="repeated__trial", attempt=2)
    write_trial(bridge, "iteration_01_validation_0004_dddddd", None, trial_name="repeated__trial", attempt=1)
    phase_payload = {
        "session_type": "patch",
        "iteration": 1,
        "candidate_idx": 1,
        "usage": [
            {
                "input_tokens": 70,
                "output_tokens": 8,
                "reasoning_output_tokens": 3,
                "cache_read_input_tokens": 60,
            }
        ],
    }
    for live in (direct, bridge):
        phase = live / "autosaddler/cycles/iter01_train_after_0001_aaaaaa/iter01_c1_patch.json"
        phase.parent.mkdir(parents=True, exist_ok=True)
        phase.write_text(json.dumps(phase_payload))
    for relative, identity in (
        ("winner/heldout-results/job/task", "winner"),
        ("baseline/heldout-results/job/task", "baseline"),
        ("baseline-agent0/heldout-results/job/task", "baseline"),
        ("baseline/heldout-results/job/second-task", "second-baseline"),
    ):
        trial = iteration / relative
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "id": identity,
                    "trial_name": f"{identity}__trial",
                    "agent_result": {"n_input_tokens": 5, "n_output_tokens": 1},
                }
            )
        )

    usage = collect_usage(tmp_path, iteration, record)

    trial_rows = [row for row in usage["rows"] if row.get("trial_id")]
    assert len(trial_rows) == 8
    assert sum(row["trial_id"] == "repeated__trial" for row in trial_rows) == 2
    assert {row["stage"] for row in trial_rows} == {
        "train",
        "validation",
        "smoke/subset",
        "baseline test",
        "winner test",
    }
    baseline_rows = [row for row in trial_rows if row["stage"] == "baseline test"]
    assert len(baseline_rows) == 2
    assert all(not row["reference"] for row in baseline_rows)
    assert all(row["candidate"] == "seed" for row in baseline_rows)
    train_row = next(row for row in trial_rows if row["stage"] == "train")
    assert train_row["input_tokens"] == 30
    assert train_row["output_tokens"] == 10
    assert train_row["source"] == "trace"
    optimizer_rows = [row for row in usage["rows"] if row["stage"] == "optimizer"]
    assert len(optimizer_rows) == 1
    assert optimizer_rows[0]["total_tokens"] == 78
    assert optimizer_rows[0]["reasoning_tokens"] == 3
    assert optimizer_rows[0]["cache_tokens"] == 60
    assert usage["coverage"] == "partial"
    assert "not provider billing" in usage["note"]


def test_ledger_counts_rejected_checks_once_and_excludes_shared_baseline(tmp_path: Path):
    iteration = tmp_path / "iterations/iteration-0001"
    live = iteration / "experiment/eval-and-optimize"
    live.mkdir(parents=True)
    run = live / "run.json"
    run.write_text(json.dumps({"id": "run"}))
    record = {
        "run": {"model": "model"},
        "optimization": {
            "run_id": "run",
            "candidates": [],
            "sources_sha256": {str(run.relative_to(tmp_path)): hashlib.sha256(run.read_bytes()).hexdigest()},
        },
    }
    for relative, identity in [
        ("results/agent-9-train-subset-2/job/task", "rejected"),
        ("results/agent-9-train-subset-2/copy/task", "rejected"),
    ]:
        folder = live / relative
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(
            json.dumps(
                {"id": identity, "trial_name": identity, "agent_result": {"n_input_tokens": 100, "n_output_tokens": 10}}
            )
        )
    baseline = tmp_path / "baseline/results/job/task"
    baseline.mkdir(parents=True)
    (baseline / "result.json").write_text(
        json.dumps(
            {
                "id": "baseline",
                "trial_name": "baseline",
                "agent_result": {"n_input_tokens": 1000, "n_output_tokens": 100},
            }
        )
    )
    usage = collect_usage(tmp_path, iteration, record)
    assert len(usage["rows"]) == 2
    assert aggregate([row for row in usage["rows"] if not row["reference"]])["total_tokens"] == 110
    assert usage["rows"][0]["stage"] == "smoke/subset"
    run.write_text(json.dumps({"id": "run", "status": "changed"}))
    with pytest.raises(ValueError, match="snapshot differs"):
        collect_usage(tmp_path, iteration, record)


def test_publish_falls_back_to_legacy_strategy_artifacts(tmp_path: Path) -> None:
    iteration = tmp_path / "iterations/iteration-0001"
    live = iteration / "experiment/eval-and-optimize"
    live.mkdir(parents=True)
    (live / "run.json").write_text(json.dumps({"id": "run"}))
    session_dir = live / "autosaddler/cycles/cycle-1"
    session_dir.mkdir(parents=True)
    (session_dir / "candidate_patch.json").write_text(
        json.dumps(
            {
                "session_type": "patch",
                "model": "model",
                "usage": [
                    {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10},
                ],
            }
        )
    )
    record = {
        "run": {"model": "agent-model"},
        "optimization": {
            "run_id": "run",
            "kind": "autosaddler",
            "candidates": [],
        },
    }
    rows = collect_usage(tmp_path, iteration, record)["rows"]
    assert len(rows) == 1
    assert rows[0]["stage"] == "optimizer"
    assert rows[0]["total_tokens"] == 110


def test_usage_enrichment_preserves_scores_and_matches_smoke_uuid():
    task: dict[str, Any] = {"trial_id": "uuid", "reward": 0.5, "input_tokens": None}
    record = {"optimization": {"candidates": [{"evaluations": {}, "smoke": [{"tasks": [task]}]}]}}
    attach_usage(
        record,
        {
            "rows": [
                {
                    "id": hashlib.sha256(b"uuid").hexdigest(),
                    "trial_id": "task__trial",
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "cache_tokens": 50,
                    "total_tokens": 110,
                    "source": "trace",
                }
            ]
        },
    )
    assert task["reward"] == 0.5
    assert task["input_tokens"] is None
    assert task["usage"]["total_tokens"] == 110


def test_ledger_validation_rejects_duplicate_executions_and_cache_double_counting():
    row = {
        "id": "one",
        "reference": False,
        "stage": "train",
        "input_tokens": 100,
        "output_tokens": 10,
        "cache_tokens": 50,
        "total_tokens": 110,
    }
    validate_usage({"version": 1, "rows": [row]})
    with pytest.raises(ValueError, match="unique"):
        validate_usage({"version": 1, "rows": [row, row]})
    with pytest.raises(ValueError, match="cache is not additional"):
        validate_usage({"version": 1, "rows": [{**row, "total_tokens": 160}]})
    with pytest.raises(ValueError, match="artifact error count"):
        validate_usage({"version": 1, "artifact_errors": -1, "rows": [row]})


def test_summary_retains_usage_and_missing_usage_coverage():
    result = EvaluationResult(
        id="evaluation",
        trials=[
            TrialResult(
                id="known",
                task_id="task-a",
                status="completed",
                metadata={"n_input_tokens": 100, "n_output_tokens": 10, "n_cache_tokens": 50},
            ),
            TrialResult(id="unknown", task_id="task-b", status="failed"),
        ],
    )
    summary = runner.summarize_evaluation(result, task_count=2, attempts=1)
    assert summary["tokens"] == {"input_tokens": 100, "output_tokens": 10, "cache_tokens": 50}
    assert summary["token_coverage"]["covered"] == 1
    assert summary["token_coverage"]["observed"] == 2
    assert summary["token_coverage"]["total_tokens"] == 110
