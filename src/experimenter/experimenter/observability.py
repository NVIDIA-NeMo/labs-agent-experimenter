# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nooa observability setup for Experimenter runs."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from enum import Enum
from itertools import islice
from pathlib import Path, PurePath
from typing import Any, cast
from uuid import UUID

import nooa.tracing as nooa_tracing
from nooa.events import ExecutionResult
from nooa.runtime.hooks import InstrumentationHooks, get_hooks, set_hooks
from nooa.tracing import enable_tracing, exporters, flush_traces

from experimenter.entities import (
    Candidate,
    Dataset,
    EvaluationResult,
    ExperimentRun,
    ResourceRef,
    RewardRecord,
    Task,
    TrialResult,
)

EXPERIMENTER_TRACE_DIRECTORY = "experimenter-traces"
_TRACE_TEXT_LIMIT = 2_000
_TRACE_COLLECTION_LIMIT = 20
_TRACE_MAX_DEPTH = 8
_TRACE_BYTES_PREFIX = 64
_TRACE_VALUE_BUDGET = 20


@dataclass
class _TraceBudget:
    remaining: int = _TRACE_VALUE_BUDGET

    def claim(self) -> bool:
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        return True


def _trace_text(value: str) -> str:
    if len(value) <= _TRACE_TEXT_LIMIT:
        return value
    return f"{value[:_TRACE_TEXT_LIMIT]}... <{len(value) - _TRACE_TEXT_LIMIT} chars omitted>"


def _trace_names(values: dict[str, Any]) -> list[str]:
    return [_trace_text(str(name)) for name in islice(values, _TRACE_COLLECTION_LIMIT)]


def _trace_identifier(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float):
        return value
    return _trace_text(str(value))


def _trace_key(value: Any) -> str:
    if value is None or isinstance(value, str | bool | int | float):
        return _trace_text(str(value))
    if isinstance(value, Enum):
        return _trace_key(value.value)
    return f"<{type(value).__name__} key omitted>"


def _unique_trace_key(value: Any, existing: dict[str, Any]) -> str:
    """Return a readable trace key without silently overwriting another entry."""
    base = _trace_key(value)
    if base not in existing:
        return base
    suffix = 2
    while f"{base}#{suffix}" in existing:
        suffix += 1
    return f"{base}#{suffix}"


def _trace_resource(resource: ResourceRef | None, *, _budget: _TraceBudget) -> dict[str, Any] | None:
    if resource is None:
        return None
    return {
        "uri": _trace_text(resource.uri),
        "description": _trace_text(resource.description),
        "metadata_keys": _trace_names(resource.metadata),
    }


def _trace_trial(trial: TrialResult, *, _budget: _TraceBudget) -> dict[str, Any]:
    """Summarize a trial without serializing outputs, resources, or metadata values."""
    return {
        "type": "TrialResult",
        "id": _trace_identifier(trial.id),
        "task_id": _trace_identifier(trial.task_id),
        "attempt": trial.attempt,
        "status": _trace_identifier(trial.status),
        "trace": _trace_resource(trial.trace, _budget=_budget),
        "metrics": _compact_entities({name: metric.value for name, metric in trial.metrics.items()}, _budget=_budget),
        "output_names": _trace_names(trial.outputs),
        "resource_names": _trace_names(trial.resources),
        "has_error": trial.error is not None,
        "metadata_keys": _trace_names(trial.metadata),
    }


def _trial_counts(trials: Sequence[TrialResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for trial in trials:
        counts[trial.status] = counts.get(trial.status, 0) + 1
    return counts


def _trace_reward(record: RewardRecord, *, _budget: _TraceBudget) -> dict[str, Any]:
    return {
        "type": "RewardRecord",
        "metrics": _compact_entities(record.metrics, _budget=_budget),
        "summary": _compact_entities(record.summary, _budget=_budget),
        "trial_count": len(record.trials),
        "trial_status_counts": _trial_counts(record.trials),
        "metadata_keys": _trace_names(record.metadata),
    }


def _trace_candidate(candidate: Candidate, *, _budget: _TraceBudget) -> dict[str, Any]:
    """Return useful candidate identity and scores without expanding trial payloads."""
    return {
        "type": "Candidate",
        "run_id": _trace_identifier(candidate.run_id),
        "label": _trace_identifier(candidate.label),
        "ancestor": _trace_identifier(candidate.ancestor),
        "generation": candidate.generation,
        "description": _trace_text(candidate.description),
        "rewards": _compact_entities(candidate.rewards, _budget=_budget),
        "killed_generation": candidate.killed_generation,
        "discarded": candidate.discarded,
    }


def _trace_evaluation(result: EvaluationResult, *, _budget: _TraceBudget) -> dict[str, Any]:
    return {
        "type": "EvaluationResult",
        "id": _trace_identifier(result.id),
        "aggregate_metrics": _compact_entities(result.aggregate_metrics, _budget=_budget),
        "trial_count": len(result.trials),
        "trial_status_counts": _trial_counts(result.trials),
        "metadata_keys": _trace_names(result.metadata),
    }


def _trace_task(task: Task, *, _budget: _TraceBudget) -> dict[str, Any]:
    return {
        "type": "Task",
        "id": _trace_identifier(task.id),
        "uri": _trace_identifier(task.uri),
        "description": _trace_text(task.description),
        "input_names": _trace_names(task.inputs),
        "resource_names": _trace_names(task.resources),
        "metric_names": _trace_names(task.metric_specs),
        "metadata_keys": _trace_names(task.metadata),
    }


def _trace_dataset(dataset: Dataset, *, _budget: _TraceBudget) -> dict[str, Any]:
    tasks = dataset.tasks
    return {
        "type": type(dataset).__name__,
        "id": _trace_identifier(dataset.id),
        "source": _trace_resource(dataset.source, _budget=_budget),
        "task_count": len(tasks),
        "task_ids": [_trace_identifier(task.id) for task in tasks[:_TRACE_COLLECTION_LIMIT]],
        "task_ids_truncated": len(tasks) > _TRACE_COLLECTION_LIMIT,
        "metadata_keys": _trace_names(dataset.metadata),
    }


def _trace_run(run: ExperimentRun, *, _budget: _TraceBudget) -> dict[str, Any]:
    return {
        "type": "ExperimentRun",
        "id": _trace_identifier(run.id),
        "agent": _trace_identifier(run.agent),
        "status": _trace_identifier(run.status),
        "progress_completed": run.progress_completed,
        "progress_total": run.progress_total,
        "progress_unit": _trace_identifier(run.progress_unit),
        "winner_agent": _trace_identifier(run.winner_agent),
        "config_keys": _trace_names(run.config_snapshot),
    }


def _trace_entity(value: Any, *, _budget: _TraceBudget) -> dict[str, Any] | None:
    if isinstance(value, Candidate):
        return _trace_candidate(value, _budget=_budget)
    if isinstance(value, EvaluationResult):
        return _trace_evaluation(value, _budget=_budget)
    if isinstance(value, RewardRecord):
        return _trace_reward(value, _budget=_budget)
    if isinstance(value, TrialResult):
        return _trace_trial(value, _budget=_budget)
    if isinstance(value, Dataset):
        return _trace_dataset(value, _budget=_budget)
    if isinstance(value, Task):
        return _trace_task(value, _budget=_budget)
    if isinstance(value, ExperimentRun):
        return _trace_run(value, _budget=_budget)
    if isinstance(value, ResourceRef):
        return _trace_resource(value, _budget=_budget)
    return None


def _compact_entities(value: Any, *, _depth: int = 0, _budget: _TraceBudget | None = None) -> Any:
    """Bound every trace value and replace Experimenter entities with summaries."""
    if _budget is None:
        _budget = _TraceBudget()
    if not _budget.claim():
        return "<trace value budget exhausted>"
    compact = _trace_entity(value, _budget=_budget)
    if compact is not None:
        return compact
    if isinstance(value, str):
        return _trace_text(value)
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        if isinstance(value, bytes):
            prefix = value[:_TRACE_BYTES_PREFIX]
        elif isinstance(value, bytearray):
            prefix = bytes(value[:_TRACE_BYTES_PREFIX])
        else:
            prefix = value[:_TRACE_BYTES_PREFIX].tobytes()
        return {
            "type": type(value).__name__,
            "size": len(value),
            "prefix_hex": prefix.hex(),
            "truncated": len(value) > _TRACE_BYTES_PREFIX,
        }
    if isinstance(value, Enum):
        return _compact_entities(value.value, _depth=_depth + 1, _budget=_budget)
    if isinstance(value, PurePath | UUID | date | datetime | time):
        return _trace_text(str(value))
    if _depth >= _TRACE_MAX_DEPTH:
        return f"<{type(value).__name__} omitted beyond trace depth {_TRACE_MAX_DEPTH}>"
    if isinstance(value, list):
        compacted = [
            _compact_entities(item, _depth=_depth + 1, _budget=_budget) for item in value[:_TRACE_COLLECTION_LIMIT]
        ]
        if len(value) > _TRACE_COLLECTION_LIMIT:
            compacted.append({"type": "TraceTruncation", "omitted_items": len(value) - _TRACE_COLLECTION_LIMIT})
        return compacted
    if isinstance(value, tuple):
        compacted = tuple(
            _compact_entities(item, _depth=_depth + 1, _budget=_budget) for item in value[:_TRACE_COLLECTION_LIMIT]
        )
        if len(value) > _TRACE_COLLECTION_LIMIT:
            compacted += ({"type": "TraceTruncation", "omitted_items": len(value) - _TRACE_COLLECTION_LIMIT},)
        return compacted
    if isinstance(value, set | frozenset):
        items = list(islice(value, _TRACE_COLLECTION_LIMIT + 1))
        compacted = [
            _compact_entities(item, _depth=_depth + 1, _budget=_budget) for item in items[:_TRACE_COLLECTION_LIMIT]
        ]
        if len(items) > _TRACE_COLLECTION_LIMIT:
            compacted.append({"type": "TraceTruncation", "omitted_items": len(value) - _TRACE_COLLECTION_LIMIT})
        return compacted
    if isinstance(value, dict):
        items = list(islice(value.items(), _TRACE_COLLECTION_LIMIT))
        compacted: dict[str, Any] = {}
        for key, item in items:
            compacted[_unique_trace_key(key, compacted)] = _compact_entities(
                item,
                _depth=_depth + 1,
                _budget=_budget,
            )
        if len(value) > _TRACE_COLLECTION_LIMIT:
            truncation_key = _unique_trace_key("__trace_truncation__", compacted)
            compacted[truncation_key] = {"omitted_items": len(value) - _TRACE_COLLECTION_LIMIT}
        return compacted
    attribute_names = _trace_names(vars(value)) if hasattr(value, "__dict__") else []
    return {
        "type": type(value).__name__,
        "attribute_names": attribute_names,
        "trace_summary": "opaque value omitted",
    }


def _compact_extra_kwargs(values: dict[str, Any], *, _budget: _TraceBudget | None = None) -> dict[str, Any]:
    if _budget is None:
        _budget = _TraceBudget()
    compacted: dict[str, Any] = {}
    for key, value in islice(values.items(), _TRACE_COLLECTION_LIMIT):
        compacted[_unique_trace_key(_trace_text(key), compacted)] = _compact_entities(value, _budget=_budget)
    return compacted


def _compact_execution_result(result: Any, *, _budget: _TraceBudget | None = None) -> Any:
    if not isinstance(result, ExecutionResult):
        return _compact_entities(result, _budget=_budget)
    return result.model_copy(
        update={
            "stdout": _trace_text(result.stdout),
            "stderr": _trace_text(result.stderr),
            # Preserve the original exception type and traceback. NOOA bounds its
            # message and formatted traceback when it records error attributes.
            "error": result.error,
            "returned_value": _compact_entities(result.returned_value, _budget=_budget),
            "images": _compact_entities(result.images, _budget=_budget),
        }
    )


class _EntityCompactingHooks:
    """Keep NOOA spans while preventing large domain-entity serialization."""

    def __init__(self, delegate: Any) -> None:
        self._delegate = delegate

    def before_agent_call(
        self,
        agent: Any,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        call_id: str,
        parent_call_id: str | None,
        **extra_kwargs: Any,
    ) -> Any:
        budget = _TraceBudget()
        return self._delegate.before_agent_call(
            agent=agent,
            method_name=method_name,
            args=tuple(_compact_entities(value, _budget=budget) for value in args),
            kwargs=_compact_extra_kwargs(kwargs, _budget=budget),
            call_id=call_id,
            parent_call_id=parent_call_id,
            **_compact_extra_kwargs(extra_kwargs, _budget=budget),
        )

    def after_agent_call(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: Exception | None,
        context: Any,
        **kwargs: Any,
    ) -> None:
        budget = _TraceBudget()
        self._delegate.after_agent_call(
            agent=agent,
            method_name=method_name,
            result=_compact_entities(result, _budget=budget),
            exception=exception,
            context=context,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def before_generation(
        self,
        agent: Any,
        method_name: str,
        strategy: str,
        generation_id: str,
        parent_generation_id: str | None,
        **kwargs: Any,
    ) -> Any:
        budget = _TraceBudget()
        return self._delegate.before_generation(
            agent=agent,
            method_name=method_name,
            strategy=strategy,
            generation_id=generation_id,
            parent_generation_id=parent_generation_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def after_generation(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: Exception | None,
        context: Any,
        generation_id: str,
        **kwargs: Any,
    ) -> None:
        budget = _TraceBudget()
        self._delegate.after_generation(
            agent=agent,
            method_name=method_name,
            result=_compact_entities(result, _budget=budget),
            exception=exception,
            context=context,
            generation_id=generation_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def before_code_execution(
        self,
        agent: Any,
        code: str,
        execution_id: str,
        generation_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        budget = _TraceBudget()
        return self._delegate.before_code_execution(
            agent=agent,
            code=_trace_text(code),
            execution_id=execution_id,
            generation_id=generation_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def before_method_invocation(
        self,
        agent: Any,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        invocation_id: str,
        **extra_kwargs: Any,
    ) -> Any:
        budget = _TraceBudget()
        return self._delegate.before_method_invocation(
            agent=agent,
            method_name=method_name,
            args=tuple(_compact_entities(value, _budget=budget) for value in args),
            kwargs=_compact_extra_kwargs(kwargs, _budget=budget),
            invocation_id=invocation_id,
            **_compact_extra_kwargs(extra_kwargs, _budget=budget),
        )

    def after_method_invocation(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: Exception | None,
        context: Any,
        invocation_id: str,
        **kwargs: Any,
    ) -> None:
        budget = _TraceBudget()
        self._delegate.after_method_invocation(
            agent=agent,
            method_name=method_name,
            result=_compact_entities(result, _budget=budget),
            exception=exception,
            context=context,
            invocation_id=invocation_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def after_code_execution(
        self,
        agent: Any,
        code: str,
        result: Any,
        exception: Exception | None,
        context: Any,
        execution_id: str,
        **kwargs: Any,
    ) -> None:
        budget = _TraceBudget()
        self._delegate.after_code_execution(
            agent=agent,
            code=_trace_text(code),
            result=_compact_execution_result(result, _budget=budget),
            exception=exception,
            context=context,
            execution_id=execution_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def before_tool_execution(
        self,
        agent: Any,
        tool_name: str,
        arguments: dict[str, Any],
        execution_id: str,
        generation_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        budget = _TraceBudget()
        return self._delegate.before_tool_execution(
            agent=agent,
            tool_name=tool_name,
            arguments=_compact_entities(arguments, _budget=budget),
            execution_id=execution_id,
            generation_id=generation_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def after_tool_execution(
        self,
        agent: Any,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any,
        exception: Exception | None,
        context: Any,
        execution_id: str,
        **kwargs: Any,
    ) -> None:
        budget = _TraceBudget()
        self._delegate.after_tool_execution(
            agent=agent,
            tool_name=tool_name,
            arguments=_compact_entities(arguments, _budget=budget),
            result=_compact_entities(result, _budget=budget),
            exception=exception,
            context=context,
            execution_id=execution_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def on_messages_built(
        self,
        agent: Any,
        method_name: str,
        messages: list[dict[str, Any]],
        generation_id: str,
        **kwargs: Any,
    ) -> None:
        budget = _TraceBudget()
        compacted_messages = _compact_entities(messages, _budget=budget)
        self._delegate.on_messages_built(
            agent=agent,
            method_name=method_name,
            messages=compacted_messages if isinstance(compacted_messages, list) else [],
            generation_id=generation_id,
            **_compact_extra_kwargs(kwargs, _budget=budget),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def _install_entity_compaction() -> None:
    hooks = get_hooks()
    if hooks is not None and not isinstance(hooks, _EntityCompactingHooks):
        # The proxy forwards the rest of InstrumentationHooks dynamically.
        hooks = cast(InstrumentationHooks, _EntityCompactingHooks(hooks))
        set_hooks(hooks)
        # NOOA caches the original hooks separately from its ContextVar. The
        # first Agent constructor calls enable_tracing() again and restores that
        # cached value, so keep the cache pointed at the trace-only proxy too.
        # Without this, compaction silently disappears as soon as the first
        # Experimenter component is instantiated.
        setattr(nooa_tracing, "_hooks", hooks)


@dataclass
class ExperimenterObservability:
    """Configured Nooa instrumentation for one Experimenter run."""

    trace_dir: Path

    def shutdown(self) -> None:
        """Flush the run's pending spans without disabling global tracing."""
        flush_traces()


def setup_experimenter_observability(*, output_dir: Path, full_trace: bool = False) -> ExperimenterObservability:
    """Configure durable journal traces, optionally retaining full trace values.

    Args:
        output_dir: Directory that receives the trace journal.
        full_trace: Keep unabridged hook values for local debugging. The default
            compacts large entities and cell output for ordinary runs.
    """
    trace_dir = output_dir / EXPERIMENTER_TRACE_DIRECTORY
    trace_dir.mkdir(parents=True, exist_ok=True)
    enable_tracing(
        exporters=[
            exporters.journal_file(trace_dir=str(trace_dir)),
        ],
    )
    if full_trace:
        hooks = get_hooks()
        if isinstance(hooks, _EntityCompactingHooks):
            set_hooks(hooks._delegate)
            setattr(nooa_tracing, "_hooks", hooks._delegate)
    else:
        _install_entity_compaction()
    return ExperimenterObservability(trace_dir=trace_dir)
