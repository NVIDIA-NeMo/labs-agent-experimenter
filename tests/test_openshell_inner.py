# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, cast

import nooa.tracing as nooa_tracing
import pytest
from doubles import make_candidate
from nooa import Agent, CodeActStrategy, strategy
from nooa.agentdoc import truncating_pformat
from nooa.config import CodeActConfig
from nooa.events import ExecutionResult
from nooa.runtime.hooks import InstrumentationHooks, get_hooks, set_hooks
from nooa.tracing._hooks_impl import OpenInferenceHooks
from nooa.unifiedllm import FakeLLMClient, LLMResponse, Tool, ToolCall
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from experimenter.entities import (
    Dataset,
    EvaluationResult,
    MetricResult,
    MetricTarget,
    ResourceRef,
    RewardRecord,
    Task,
    TrialResult,
)
from experimenter.experimenter import observability
from experimenter.experimenter.components.analyzer import TraceRootCauseAnalyzer
from experimenter.experimenter.components.terminator import ConvergenceTerminator
from experimenter.experimenter.components.trace_explorer import TraceExplorer


def test_setup_observability_keeps_local_journal_durable_and_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakeExporters:
        @staticmethod
        def journal_file(*, trace_dir: str) -> str:
            captured["trace_dir"] = trace_dir
            return "journal-file-exporter"

    monkeypatch.setattr(observability.exporters, "journal_file", FakeExporters.journal_file)
    monkeypatch.setattr(
        observability,
        "enable_tracing",
        lambda *, exporters: captured.update(exporters=exporters),
    )

    configured = observability.setup_experimenter_observability(output_dir=tmp_path)

    trace_dir = tmp_path / "experimenter-traces"
    assert trace_dir.is_dir()
    assert configured.trace_dir == trace_dir
    assert captured["trace_dir"] == str(trace_dir)
    configured_exporters = captured["exporters"]
    assert isinstance(configured_exporters, list)
    assert configured_exporters == ["journal-file-exporter"]


def test_observability_shutdown_flushes_traces(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(observability.exporters, "journal_file", lambda *, trace_dir: trace_dir)
    monkeypatch.setattr(observability, "enable_tracing", lambda **_kwargs: None)
    flushed: list[bool] = []
    monkeypatch.setattr(observability, "flush_traces", lambda: flushed.append(True))

    observability.setup_experimenter_observability(output_dir=tmp_path).shutdown()

    assert flushed == [True]


def test_entity_compacting_hooks_keep_trace_identity_without_trial_payloads() -> None:
    captured: dict[str, dict[str, Any]] = {}

    class FakeHooks:
        def before_agent_call(self, **kwargs: Any) -> str:
            captured["before"] = kwargs
            return "span-context"

        def after_agent_call(self, **kwargs: Any) -> None:
            captured["after"] = kwargs

    candidate = make_candidate(
        rewards={
            "validation": RewardRecord(
                metrics={"reward": 0.75},
                trials=[
                    TrialResult(
                        id="trial-1",
                        task_id="task-1",
                        status="completed",
                        outputs={"large": "x" * 100_000},
                    )
                ],
            )
        }
    )
    hooks = observability._EntityCompactingHooks(FakeHooks())

    context = hooks.before_agent_call(
        agent="agent",
        method_name="select",
        args=([candidate],),
        kwargs={"candidates": [candidate], "k": 1},
        call_id="call-1",
        parent_call_id=None,
    )
    hooks.after_agent_call(
        agent="agent",
        method_name="select",
        result=[candidate],
        exception=None,
        context=context,
    )

    positional = captured["before"]["args"][0][0]
    keyword = captured["before"]["kwargs"]["candidates"][0]
    result = captured["after"]["result"][0]
    assert positional == keyword == result
    assert positional["label"] == candidate.label
    assert positional["rewards"] == {
        "validation": {
            "type": "RewardRecord",
            "metrics": {"reward": 0.75},
            "summary": None,
            "trial_count": 1,
            "trial_status_counts": {"completed": 1},
            "metadata_keys": [],
        }
    }
    assert "trials" not in str(positional)
    assert candidate.rewards["validation"].trials[0].outputs["large"] == "x" * 100_000


def test_large_experimenter_entities_are_bounded_for_tracing() -> None:
    trial = TrialResult(
        id="trial-1",
        task_id="task-1",
        status="failed",
        outputs={"large": "x" * 100_000},
        error={"message": "x" * 100_000},
        metadata={"details": "x" * 100_000},
    )
    reward = RewardRecord(metrics={"reward": 0.25}, trials=[trial])
    evaluation = EvaluationResult(
        id="evaluation-1",
        aggregate_metrics={"reward": 0.25},
        trials=[trial],
        metadata={"details": "x" * 100_000},
    )
    task = Task(id="task-1", inputs={"large": "x" * 100_000}, metadata={"details": "x" * 100_000})
    dataset = Dataset(id="dataset-1", tasks=[task], metadata={"details": "x" * 100_000})

    compacted = observability._compact_entities(
        {"evaluation": evaluation, "reward": reward, "trial": trial, "dataset": dataset, "task": task}
    )

    assert compacted["evaluation"] == {
        "type": "EvaluationResult",
        "id": "evaluation-1",
        "aggregate_metrics": {"reward": 0.25},
        "trial_count": 1,
        "trial_status_counts": {"failed": 1},
        "metadata_keys": ["details"],
    }
    assert compacted["reward"]["trial_count"] == 1
    assert compacted["trial"]["output_names"] == ["large"]
    assert compacted["dataset"]["task_ids"] == ["task-1"]
    assert compacted["task"]["input_names"] == ["large"]
    assert "x" * 1_000 not in str(compacted)
    assert evaluation.trials[0].outputs["large"] == "x" * 100_000


def test_entity_compaction_covers_generated_methods_tools_and_execute_python() -> None:
    captured: dict[str, dict[str, Any]] = {}

    class FakeHooks:
        def before_method_invocation(self, **kwargs: Any) -> str:
            captured["method_input"] = kwargs
            return "method-context"

        def after_method_invocation(self, **kwargs: Any) -> None:
            captured["method_output"] = kwargs

        def before_tool_execution(self, **kwargs: Any) -> str:
            captured["tool_input"] = kwargs
            return "tool-context"

        def after_tool_execution(self, **kwargs: Any) -> None:
            captured["tool_output"] = kwargs

        def after_code_execution(self, **kwargs: Any) -> None:
            captured["code_output"] = kwargs

    evaluation = EvaluationResult(
        id="evaluation-1",
        trials=[TrialResult(id="trial-1", task_id="task-1", status="completed", outputs={"large": "x" * 100_000})],
    )
    hooks = observability._EntityCompactingHooks(FakeHooks())
    method_context = hooks.before_method_invocation(
        agent="agent",
        method_name="analyze",
        args=(),
        kwargs={"evaluation": evaluation},
        invocation_id="method-1",
    )
    hooks.after_method_invocation(
        agent="agent",
        method_name="analyze",
        result=evaluation,
        exception=None,
        context=method_context,
        invocation_id="method-1",
    )
    tool_context = hooks.before_tool_execution(
        agent="agent",
        tool_name="evaluate",
        arguments={"evaluation": evaluation},
        execution_id="tool-1",
    )
    hooks.after_tool_execution(
        agent="agent",
        tool_name="evaluate",
        arguments={"evaluation": evaluation},
        result=evaluation,
        exception=None,
        context=tool_context,
        execution_id="tool-1",
    )
    execution_error = ValueError("x" * 100_000)
    execution = ExecutionResult(
        stdout="x" * 100_000,
        stderr="x" * 100_000,
        error=execution_error,
        returned_value=evaluation,
        explicit_return=True,
        images=[{"type": "image", "data": "x" * 100_000}],
    )
    hooks.after_code_execution(
        agent="agent",
        code="return evaluation",
        result=execution,
        exception=None,
        context="code-context",
        execution_id="code-1",
    )

    assert captured["method_input"]["kwargs"]["evaluation"]["id"] == evaluation.id
    assert captured["method_output"]["result"]["id"] == evaluation.id
    assert captured["tool_input"]["arguments"]["evaluation"]["id"] == evaluation.id
    assert captured["tool_output"]["result"]["id"] == evaluation.id
    traced_execution = captured["code_output"]["result"]
    assert traced_execution is not execution
    assert traced_execution.returned_value["id"] == evaluation.id
    assert len(traced_execution.stdout) < 3_000
    assert len(traced_execution.stderr) < 3_000
    assert traced_execution.error is execution_error
    assert "x" * 3_000 not in str(traced_execution.images)
    assert execution.returned_value is evaluation
    assert execution.stdout == "x" * 100_000
    assert execution.images[0]["data"] == "x" * 100_000
    assert "x" * 3_000 not in str(traced_execution.returned_value)


@pytest.mark.parametrize(
    "payload_factory",
    [
        lambda: make_candidate(
            rewards={
                "validation": RewardRecord(
                    trials=[
                        TrialResult(
                            id=f"trial-{index}",
                            task_id=f"task-{index}",
                            status="completed",
                            outputs={"large": "x" * 100_000},
                        )
                        for index in range(30)
                    ]
                )
            }
        ),
        lambda: EvaluationResult(
            id="evaluation-1",
            trials=[
                TrialResult(
                    id=f"trial-{index}",
                    task_id=f"task-{index}",
                    status="completed",
                    outputs={"large": "x" * 100_000},
                )
                for index in range(30)
            ],
        ),
        lambda: Dataset(
            id="dataset-1",
            tasks=[Task(id=f"task-{index}", inputs={"large": "x" * 100_000}) for index in range(30)],
        ),
        lambda: {"large_text": "x" * 3_000_000},
        lambda: {"large_bytes": b"x" * 3_000_000},
        lambda: {"nested": [["x" * 100_000 for _ in range(30)] for _ in range(30)]},
    ],
    ids=("candidate", "evaluation", "dataset", "text", "bytes", "nested"),
)
def test_trace_compaction_ab_reduces_serialization_size_and_cost(payload_factory: Any) -> None:
    """A/B the unwrapped trace payload against the value given to tracing after the fix."""
    payload = payload_factory()

    control_started = perf_counter()
    control = truncating_pformat(
        payload,
        max_chars=None,
        max_depth=None,
        max_length=None,
        max_string=None,
    )
    control_elapsed = perf_counter() - control_started
    fixed_started = perf_counter()
    fixed = json.dumps(observability._compact_entities(payload), default=repr)
    fixed_elapsed = perf_counter() - fixed_started

    assert len(control) > 100_000
    assert len(fixed) < 50_000
    assert fixed_elapsed < control_elapsed


def test_trace_compaction_bounds_opaque_objects() -> None:
    @dataclass
    class OpaquePayload:
        identity: str
        large: str

    compacted = observability._compact_entities(OpaquePayload(identity="kept-out-of-band", large="x" * 1_000_000))

    assert compacted == {
        "type": "OpaquePayload",
        "attribute_names": ["identity", "large"],
        "trace_summary": "opaque value omitted",
    }


def test_trace_compaction_bounds_binary_prefix_without_copying_full_value() -> None:
    payload = bytearray(b"x" * 3_000_000)

    compacted_bytearray = observability._compact_entities(payload)
    compacted_memoryview = observability._compact_entities(memoryview(payload))

    for compacted, expected_type in (
        (compacted_bytearray, "bytearray"),
        (compacted_memoryview, "memoryview"),
    ):
        assert compacted == {
            "type": expected_type,
            "size": len(payload),
            "prefix_hex": (b"x" * 64).hex(),
            "truncated": True,
        }


def test_trace_compaction_preserves_colliding_mapping_entries() -> None:
    compacted = observability._compact_entities(
        {
            Path("first"): "path-one",
            Path("second"): "path-two",
            "1": "string-one",
            1: "integer-one",
        }
    )

    assert len(compacted) == 4
    assert set(compacted.values()) == {"path-one", "path-two", "string-one", "integer-one"}
    assert compacted["<PosixPath key omitted>"] == "path-one"
    assert compacted["<PosixPath key omitted>#2"] == "path-two"
    assert compacted["1"] == "string-one"
    assert compacted["1#2"] == "integer-one"


def test_entity_compaction_bounds_message_snapshots_without_mutating_llm_messages() -> None:
    captured: dict[str, Any] = {}

    class CapturingHooks:
        def on_messages_built(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    system_content = "system context " * 20_000
    messages = [{"role": "system", "content": system_content}, {"role": "user", "content": "question"}]

    observability._EntityCompactingHooks(CapturingHooks()).on_messages_built(
        agent="agent",
        method_name="run",
        messages=messages,
        generation_id="generation-1",
        context_stats={"large": "x" * 100_000},
    )

    assert messages[0]["content"] is system_content
    assert len(captured["messages"][0]["content"]) < 3_000
    assert len(str(captured["context_stats"])) < 3_000


def test_entity_compaction_covers_generation_code_and_extra_hook_values() -> None:
    captured: dict[str, dict[str, Any]] = {}

    class CapturingHooks:
        def __getattr__(self, name: str) -> Any:
            def capture(**kwargs: Any) -> str:
                captured[name] = kwargs
                return f"{name}-context"

            return capture

    hooks = observability._EntityCompactingHooks(CapturingHooks())
    large = {"payload": "x" * 100_000}
    many_large = {f"payload_{index}": large for index in range(30)}
    long_code = "x = 1\n" * 20_000
    long_error: ValueError | None = None
    try:
        raise ValueError("x" * 100_000)
    except ValueError as exception:
        long_error = exception
    assert long_error.__traceback__ is not None

    hooks.before_agent_call(
        "agent",
        "run",
        tuple(large for _ in range(30)),
        many_large,
        "call",
        None,
        **many_large,
    )
    hooks.after_agent_call("agent", "run", large, long_error, "context", baggage=large)
    hooks.before_generation("agent", "run", "codeact", "generation", None, baggage=large)
    hooks.after_generation("agent", "run", large, long_error, "context", "generation", baggage=large)
    hooks.before_code_execution("agent", long_code, "execution", baggage=large)
    hooks.after_code_execution("agent", long_code, large, long_error, "context", "execution", baggage=large)
    hooks.before_method_invocation("agent", "generated", (), {}, "method", baggage=large)
    hooks.after_method_invocation("agent", "generated", large, long_error, "context", "method", baggage=large)
    hooks.before_tool_execution("agent", "tool", large, "tool", baggage=large)
    hooks.after_tool_execution("agent", "tool", large, large, long_error, "context", "tool", baggage=large)

    assert all(value["exception"] is long_error for name, value in captured.items() if name.startswith("after_"))
    values_without_exceptions = {
        name: {key: value for key, value in hook_values.items() if key != "exception"}
        for name, hook_values in captured.items()
    }
    serialized = json.dumps(values_without_exceptions, default=repr)
    assert all(len(json.dumps(value, default=repr)) < 50_000 for value in values_without_exceptions.values())
    assert "x" * 3_000 not in serialized
    assert len(captured["before_code_execution"]["code"]) < len(long_code)
    assert len(captured["after_code_execution"]["code"]) < len(long_code)
    assert captured["after_generation"]["exception"] is long_error


@pytest.mark.asyncio
async def test_entity_compaction_does_not_change_values_seen_by_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    traced: dict[str, Any] = {}

    async def no_pending_journal() -> None:
        return None

    monkeypatch.setattr("nooa.runtime.method_wrapper._flush_litellm_journal", no_pending_journal)

    class FakeHooks:
        def before_agent_call(self, **kwargs: Any) -> str:
            traced["input"] = kwargs["kwargs"]
            return "span-context"

        def after_agent_call(self, **kwargs: Any) -> None:
            traced["output"] = kwargs["result"]

    class EchoAgent(Agent):
        async def choose(
            self, *, candidates: list[Any], evaluation: EvaluationResult, dataset: Dataset
        ) -> tuple[list[Any], EvaluationResult, Dataset]:
            assert isinstance(candidates[0], type(candidate))
            assert evaluation is evaluation_result
            assert dataset is source_dataset
            return candidates, evaluation, dataset

    candidate = make_candidate()
    evaluation_result = EvaluationResult(id="evaluation-1", trials=[])
    source_dataset = Dataset(id="dataset-1", tasks=[])
    # Agent construction normally auto-enables tracing from OTLP_ENDPOINT and
    # may contact a developer's configured viewer. Disable that process-global
    # side effect, then install the isolated test hook after construction.
    monkeypatch.setattr("nooa.agent._try_auto_enable_tracing", lambda: None)
    agent = EchoAgent(llm=FakeLLMClient())
    previous_hooks = get_hooks()
    set_hooks(cast(InstrumentationHooks, observability._EntityCompactingHooks(FakeHooks())))
    try:
        result = await agent.choose(candidates=[candidate], evaluation=evaluation_result, dataset=source_dataset)
    finally:
        set_hooks(previous_hooks)

    assert result[0][0] is candidate
    assert result[1] is evaluation_result
    assert result[2] is source_dataset
    assert traced["input"]["candidates"][0]["label"] == candidate.label
    assert traced["input"]["evaluation"]["id"] == evaluation_result.id
    assert traced["input"]["dataset"]["id"] == source_dataset.id
    assert traced["output"][0][0]["label"] == candidate.label
    assert traced["output"][1]["id"] == evaluation_result.id
    assert traced["output"][2]["id"] == source_dataset.id


@pytest.mark.asyncio
async def test_entity_compaction_does_not_change_llm_request(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[dict[str, Any]] = []
    traced: dict[str, Any] = {}

    async def no_pending_journal() -> None:
        return None

    monkeypatch.setattr("nooa.runtime.method_wrapper._flush_litellm_journal", no_pending_journal)

    class RecordingLLM(FakeLLMClient):
        async def acall(
            self,
            messages: list[dict[str, Any]],
            tools: list[Tool] | None = None,
            output_model: type[Any] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            requests.append(
                {
                    "messages": deepcopy(messages),
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "description": tool.description,
                                "parameters": tool.get_parameter_schema(),
                            },
                        }
                        for tool in tools or []
                    ],
                    "output_schema": output_model.model_json_schema() if output_model is not None else None,
                    # Each Agent instance intentionally gets its own cache identity;
                    # it is unrelated to tracing and is not prompt/tool content.
                    "kwargs": {key: value for key, value in kwargs.items() if key != "prompt_cache_key"},
                }
            )
            return await super().acall(messages, tools, output_model, **kwargs)

    class TraceHooks:
        def before_agent_call(self, **kwargs: Any) -> None:
            traced["input"] = kwargs["kwargs"]

        def after_agent_call(self, **kwargs: Any) -> None:
            traced["output"] = kwargs["result"]

        def __getattr__(self, name: str) -> Any:
            if name.startswith("before_"):
                return lambda **_kwargs: None
            return lambda **_kwargs: None

    class CandidatePromptAgent(Agent):
        @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=1)))
        async def choose(self, *, candidates: list[Any]) -> str:  # ty: ignore[empty-body]
            """Return the label of the first candidate."""
            ...

    def llm() -> RecordingLLM:
        return RecordingLLM(
            scripted_responses=[
                LLMResponse(
                    raw_response=None,
                    finish_reason="tool_calls",
                    parts=(
                        ToolCall(
                            id="call-execute",
                            name="execute_python",
                            arguments='{"code":"return_result(result=candidates[0].label)"}',
                        ),
                    ),
                )
            ]
        )

    candidate = make_candidate(
        rewards={
            "validation": RewardRecord(
                metrics={"reward": 0.75},
                trials=[
                    TrialResult(
                        id="trial-1",
                        task_id="task-1",
                        status="completed",
                        outputs={"large": "x" * 100_000},
                    )
                ],
            )
        }
    )
    control_agent = CandidatePromptAgent(llm=llm())
    traced_agent = CandidatePromptAgent(llm=llm())
    previous_hooks = get_hooks()
    try:
        set_hooks(None)
        control_result = await control_agent.choose(candidates=[candidate])
        set_hooks(cast(InstrumentationHooks, observability._EntityCompactingHooks(TraceHooks())))
        traced_result = await traced_agent.choose(candidates=[candidate])
    finally:
        set_hooks(previous_hooks)

    assert control_result == traced_result == candidate.label
    assert len(requests) == 2

    def normalize_request_ids(value: Any) -> Any:
        if isinstance(value, str):
            return re.sub(r"prefill_[0-9a-f]{8}", "prefill_<id>", value)
        if isinstance(value, list):
            return [normalize_request_ids(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize_request_ids(item) for key, item in value.items()}
        return value

    assert normalize_request_ids(requests[0]) == normalize_request_ids(requests[1])
    assert traced["input"]["candidates"][0]["label"] == candidate.label
    assert "x" * 1_000 not in str(traced)
    assert candidate.rewards["validation"].trials[0].outputs["large"] == "x" * 100_000


@pytest.mark.asyncio
async def test_entity_compaction_does_not_change_real_terminator_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[dict[str, Any]] = []

    async def no_pending_journal() -> None:
        return None

    monkeypatch.setattr("nooa.runtime.method_wrapper._flush_litellm_journal", no_pending_journal)

    class RecordingLLM(FakeLLMClient):
        async def acall(
            self,
            messages: list[dict[str, Any]],
            tools: list[Tool] | None = None,
            output_model: type[Any] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            requests.append(
                {
                    "messages": deepcopy(messages),
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "description": tool.description,
                                "parameters": tool.get_parameter_schema(),
                            },
                        }
                        for tool in tools or []
                    ],
                    "output_schema": output_model.model_json_schema() if output_model is not None else None,
                    # Each Agent instance intentionally gets its own cache identity;
                    # it is unrelated to tracing and is not prompt/tool content.
                    "kwargs": {key: value for key, value in kwargs.items() if key != "prompt_cache_key"},
                }
            )
            return await super().acall(messages, tools, output_model, **kwargs)

    class FormattingTraceHooks:
        def __init__(self) -> None:
            self.serialized_sizes: list[int] = []

        def before_agent_call(self, **kwargs: Any) -> None:
            self._format(kwargs)

        def __getattr__(self, name: str) -> Any:
            return lambda **kwargs: self._format(kwargs)

        def _format(self, value: Any) -> None:
            serialized = truncating_pformat(
                value,
                max_chars=None,
                max_depth=None,
                max_length=None,
                max_string=None,
            )
            self.serialized_sizes.append(len(serialized))

    def llm() -> RecordingLLM:
        return RecordingLLM(
            scripted_responses=[
                LLMResponse(
                    raw_response=None,
                    finish_reason="tool_calls",
                    parts=(
                        ToolCall(
                            id="call-execute",
                            name="execute_python",
                            arguments='{ "code": "return_result(result=False)" }',
                        ),
                    ),
                )
            ]
        )

    candidates = [
        make_candidate(
            label=f"agent-{generation}",
            generation=generation,
            rewards={
                "validation": RewardRecord(
                    metrics={"reward": 0.25 + generation / 10},
                    trials=[
                        TrialResult(
                            id=f"trial-{generation}",
                            task_id=f"task-{generation}",
                            status="completed",
                            outputs={"large": "x" * 100_000},
                        )
                    ],
                )
            },
        )
        for generation in range(3)
    ]
    analysis = "same unresolved failure evidence\n" * 4_000
    control = ConvergenceTerminator(
        llm=llm(),
        objective_metrics=[MetricTarget(name="reward", direction="maximize")],
    )
    instrumented = ConvergenceTerminator(
        llm=llm(),
        objective_metrics=[MetricTarget(name="reward", direction="maximize")],
    )
    unbounded_hooks = FormattingTraceHooks()
    compacted_hooks = FormattingTraceHooks()
    previous_hooks = get_hooks()
    try:
        set_hooks(cast(InstrumentationHooks, unbounded_hooks))
        started = perf_counter()
        control_result = await control.assess_convergence(candidates=candidates, prior_analysis=analysis)
        control_elapsed = perf_counter() - started
        set_hooks(cast(InstrumentationHooks, observability._EntityCompactingHooks(compacted_hooks)))
        started = perf_counter()
        instrumented_result = await instrumented.assess_convergence(
            candidates=candidates,
            prior_analysis=analysis,
        )
        instrumented_elapsed = perf_counter() - started
    finally:
        set_hooks(previous_hooks)

    assert control_result == instrumented_result
    assert len(requests) == 2

    def normalize_request_ids(value: Any) -> Any:
        if isinstance(value, str):
            return re.sub(r"prefill_[0-9a-f]{8}", "prefill_<id>", value)
        if isinstance(value, list):
            return [normalize_request_ids(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize_request_ids(item) for key, item in value.items()}
        return value

    assert normalize_request_ids(requests[0]) == normalize_request_ids(requests[1])
    assert max(unbounded_hooks.serialized_sizes) > 100_000
    assert max(compacted_hooks.serialized_sizes) < 50_000
    assert instrumented_elapsed < control_elapsed
    print(
        json.dumps(
            {
                "assess_convergence_llm": {
                    "unbounded_ms": round(control_elapsed * 1_000, 3),
                    "compacted_ms": round(instrumented_elapsed * 1_000, 3),
                    "speedup": round(control_elapsed / instrumented_elapsed, 1),
                }
            }
        )
    )


def test_entity_compaction_preserves_other_deterministic_method_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class FormattingHooks:
        def __init__(self) -> None:
            self.method_names: list[str] = []
            self.serialized_sizes: list[int] = []

        def before_agent_call(self, **kwargs: Any) -> None:
            self.method_names.append(kwargs["method_name"])
            self._format(kwargs)

        def __getattr__(self, name: str) -> Any:
            return lambda **kwargs: self._format(kwargs)

        def _format(self, value: Any) -> None:
            serialized = truncating_pformat(
                value,
                max_chars=None,
                max_depth=None,
                max_length=None,
                max_string=None,
            )
            self.serialized_sizes.append(len(serialized))

    fake_llm = FakeLLMClient()
    analyzer = TraceRootCauseAnalyzer(workspace=tmp_path, llm=fake_llm, load_trace=TraceExplorer.from_ref)
    terminator = ConvergenceTerminator(
        llm=fake_llm,
        objective_metrics=[MetricTarget(name="reward", direction="maximize", target=0.9)],
    )
    large_output = "output payload that deterministic methods do not inspect " * 4_000
    evaluation = EvaluationResult(
        id="evaluation-1",
        trials=[
            TrialResult(
                id=f"trial-{index}",
                task_id=f"task-{index % 4}",
                status="completed",
                trace=ResourceRef(uri=f"trace://{index}"),
                outputs={"large": large_output},
                metrics={"reward": MetricResult(name="reward", value=index / 100)},
            )
            for index in range(40)
        ],
    )
    candidates = [
        make_candidate(
            label=f"agent-{index}",
            generation=index,
            rewards={
                "validation": RewardRecord(
                    metrics={"reward": index / 10},
                    trials=[
                        TrialResult(
                            id=f"candidate-trial-{index}",
                            task_id=f"task-{index}",
                            status="completed",
                            outputs={"large": large_output},
                        )
                    ],
                )
            },
        )
        for index in range(10)
    ]

    calls = {
        "_task_metric_means": lambda: analyzer._task_metric_means(evaluation),
        "_task_trace_refs": lambda: analyzer._task_trace_refs(evaluation),
        "assess_objective_reached": lambda: terminator.assess_objective_reached(candidates),
    }

    def time_calls(hooks: InstrumentationHooks) -> tuple[dict[str, Any], dict[str, float]]:
        set_hooks(hooks)
        results: dict[str, Any] = {}
        timings: dict[str, float] = {}
        for name, call in calls.items():
            samples: list[float] = []
            for _ in range(3):
                started = perf_counter()
                results[name] = call()
                samples.append(perf_counter() - started)
            timings[name] = median(samples)
        return results, timings

    unbounded_hooks = FormattingHooks()
    compacted_hooks = FormattingHooks()
    previous_hooks = get_hooks()
    try:
        control_results, control_timings = time_calls(cast(InstrumentationHooks, unbounded_hooks))
        traced_results, traced_timings = time_calls(
            cast(InstrumentationHooks, observability._EntityCompactingHooks(compacted_hooks))
        )
    finally:
        set_hooks(previous_hooks)

    assert control_results == traced_results
    assert set(compacted_hooks.method_names) >= {
        "_task_metric_means",
        "_task_trace_refs",
        "assess_objective_reached",
    }
    assert max(compacted_hooks.serialized_sizes) < 50_000
    assert max(unbounded_hooks.serialized_sizes) > 100_000
    for method_name in calls:
        assert traced_timings[method_name] < control_timings[method_name]
    print(
        json.dumps(
            {
                method_name: {
                    "unbounded_ms": round(control_timings[method_name] * 1_000, 3),
                    "compacted_ms": round(traced_timings[method_name] * 1_000, 3),
                    "speedup": round(control_timings[method_name] / traced_timings[method_name], 1),
                }
                for method_name in calls
            },
            sort_keys=True,
        )
    )


def test_profile_real_nooa_serialization_overhead(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class NoopExporter(SpanExporter):
        def __init__(self) -> None:
            self.span_count = 0

        def export(self, spans: Any) -> SpanExportResult:
            self.span_count += len(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

    class ConstantSerializationHooks(OpenInferenceHooks):
        @staticmethod
        def _safe_json_value(obj: Any, max_chars: int = 50_000) -> str:
            return '{"trace_value":"omitted"}'

        @staticmethod
        def _safe_serialize(obj: Any, max_chars: int = 50_000) -> str:
            return "<trace value omitted>"

        @staticmethod
        def _safe_serialize_execution_result(result: Any, max_chars: int = 50_000) -> str:
            return '{"returned_value":"omitted"}'

    fake_llm = FakeLLMClient()
    analyzer = TraceRootCauseAnalyzer(workspace=tmp_path, llm=fake_llm, load_trace=TraceExplorer.from_ref)
    terminator = ConvergenceTerminator(
        llm=fake_llm,
        objective_metrics=[MetricTarget(name="reward", direction="maximize", target=0.9)],
    )
    large_output = "large trial output " * 10_000
    evaluation = EvaluationResult(
        id="evaluation-profile",
        trials=[
            TrialResult(
                id=f"trial-{index}",
                task_id=f"task-{index % 4}",
                status="completed",
                trace=ResourceRef(uri=f"trace://{index}"),
                outputs={"large": large_output},
                metrics={"reward": MetricResult(name="reward", value=index / 100)},
            )
            for index in range(40)
        ],
    )
    candidates = [
        make_candidate(
            label=f"agent-{index}",
            generation=index,
            rewards={
                "validation": RewardRecord(
                    metrics={"reward": index / 10},
                    trials=[
                        TrialResult(
                            id=f"candidate-trial-{index}",
                            task_id=f"task-{index}",
                            status="completed",
                            outputs={"large": large_output},
                        )
                    ],
                )
            },
        )
        for index in range(10)
    ]
    calls = {
        "_task_metric_means": lambda: analyzer._task_metric_means(evaluation),
        "_task_trace_refs": lambda: analyzer._task_trace_refs(evaluation),
        "assess_objective_reached": lambda: terminator.assess_objective_reached(candidates),
    }
    exporter = NoopExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("nooa-serialization-profile")

    def time_calls(hooks: InstrumentationHooks | None) -> dict[str, float]:
        set_hooks(hooks)
        timings: dict[str, float] = {}
        for name, call in calls.items():
            samples: list[float] = []
            for _ in range(3):
                started = perf_counter()
                call()
                samples.append(perf_counter() - started)
            timings[name] = median(samples)
        return timings

    previous_hooks = get_hooks()
    try:
        baseline = time_calls(None)
        constant = time_calls(cast(InstrumentationHooks, ConstantSerializationHooks(tracer)))
        real = time_calls(cast(InstrumentationHooks, OpenInferenceHooks(tracer)))
    finally:
        set_hooks(previous_hooks)
        provider.shutdown()

    assert exporter.span_count == len(calls) * 3 * 2
    assert sum(real.values()) > sum(constant.values())
    print(
        json.dumps(
            {
                name: {
                    "tracing_off_ms": round(baseline[name] * 1_000, 3),
                    "constant_serialization_ms": round(constant[name] * 1_000, 3),
                    "real_serialization_ms": round(real[name] * 1_000, 3),
                    "serialization_ms": round((real[name] - constant[name]) * 1_000, 3),
                }
                for name in calls
            },
            sort_keys=True,
        )
    )


def test_setup_observability_installs_entity_compacting_hooks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    delegate = object()
    installed: list[object] = []
    monkeypatch.setattr(observability.exporters, "jsonl", lambda *, trace_dir: trace_dir)
    monkeypatch.setattr(observability, "enable_tracing", lambda **_kwargs: None)
    monkeypatch.setattr(observability, "get_hooks", lambda: delegate)
    monkeypatch.setattr(observability, "set_hooks", installed.append)
    monkeypatch.setattr(observability.nooa_tracing, "_hooks", delegate)

    observability.setup_experimenter_observability(output_dir=tmp_path)

    assert len(installed) == 1
    assert isinstance(installed[0], observability._EntityCompactingHooks)
    assert installed[0]._delegate is delegate
    assert observability.nooa_tracing._hooks is installed[0]  # noqa: SLF001


def test_entity_compacting_hooks_survive_nooa_reregistration(monkeypatch: pytest.MonkeyPatch) -> None:
    delegate = cast(InstrumentationHooks, object())
    previous_hooks = get_hooks()
    previous_cached_hooks = nooa_tracing._hooks  # noqa: SLF001
    try:
        set_hooks(delegate)
        monkeypatch.setattr(nooa_tracing, "_hooks", delegate)

        observability._install_entity_compaction()
        compacting_hooks = get_hooks()
        assert isinstance(compacting_hooks, observability._EntityCompactingHooks)

        # The first Agent constructor takes this path through NOOA's one-time
        # auto-tracing setup. It must not restore the unwrapped delegate.
        nooa_tracing.register_hooks_in_current_context()

        assert get_hooks() is compacting_hooks
    finally:
        set_hooks(previous_hooks)
        nooa_tracing._hooks = previous_cached_hooks  # noqa: SLF001
