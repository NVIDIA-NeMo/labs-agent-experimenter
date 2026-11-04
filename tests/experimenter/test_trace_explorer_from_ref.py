# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local OTLP and journal trace artifacts."""

import json

import pytest

from experimenter.entities import ResourceRef
from experimenter.experimenter.components.trace_explorer import TraceExplorer


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ["https://example.com/traces/abc123", "s3://traces/abc123"])
async def test_remote_trace_references_are_rejected(uri: str) -> None:
    with pytest.raises(ValueError, match="local"):
        await TraceExplorer.from_ref(ResourceRef(uri=uri))


# ---------------------------------------------------------------------------
# backend-specific parsing
# ---------------------------------------------------------------------------


def test_otlp_record_still_reads_token_counts_from_attributes():
    from experimenter.experimenter.components.trace_explorer import _span_from_otlp_record

    record = {
        "spanId": "abc",
        "traceId": "def",
        "name": "llm",
        "attributes": {
            "openinference.span.kind": "LLM",
            "llm.token_count.prompt": 100,
            "llm.token_count.completion": 20,
        },
    }
    span = _span_from_otlp_record(record)
    assert span.token_counts == {"prompt": 100, "completion": 20}


async def test_from_ref_still_reads_a_local_otlp_jsonl(tmp_path):
    span = {
        "spanId": "abc",
        "traceId": "def",
        "name": "llm",
        "attributes": {"openinference.span.kind": "LLM"},
    }
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}) + "\n", encoding="utf-8")
    ref = ResourceRef(uri=f"file://{path}", description="", metadata={"trace_format": "otlp"})

    explorer = await TraceExplorer.from_ref(ref)
    assert explorer is not None


async def test_from_ref_rehydrates_a_local_nooa_journal_trace(tmp_path):
    path = tmp_path / "session.nooa.jsonl"
    records = [
        {
            "nooaJournal": {
                "format": "nooa.message_journal",
                "version": 1,
                "type": "manifest",
                "session_id": "session-1",
            }
        },
        {
            "nooaJournal": {
                "format": "nooa.message_journal",
                "version": 1,
                "type": "blocks",
                "session_id": "session-1",
                "blocks": [
                    {"hash": "sha256:system", "content": "Follow the instructions."},
                    {"hash": "sha256:user", "content": "Find the answer."},
                    {"hash": "sha256:answer", "content": "The answer is 42."},
                    {"hash": "sha256:reasoning", "content": "I should calculate it."},
                    {"hash": "sha256:args", "content": '{"query":"answer"}'},
                ],
            }
        },
        {
            "nooaJournal": {
                "format": "nooa.message_journal",
                "version": 1,
                "type": "call",
                "session_id": "session-1",
                "call": {
                    "call_id": "call-1",
                    "session_id": "session-1",
                    "span_id": "1111111111111111",
                    "model": "provider/model",
                    "input_skeleton": [
                        {"role": "system", "parts": [{"block_hash": "sha256:system"}]},
                        {"role": "user", "parts": [{"block_hash": "sha256:user"}]},
                    ],
                    "output_messages": [
                        {
                            "role": "assistant",
                            "parts": [{"block_hash": "sha256:answer"}],
                            "reasoning_content_hash": "sha256:reasoning",
                            "tool_calls": [
                                {
                                    "id": "tool-1",
                                    "type": "function",
                                    "function": {"name": "search", "arguments_hash": "sha256:args"},
                                }
                            ],
                        }
                    ],
                    "tokens": {"prompt": 20, "completion": 5, "cached": 10},
                },
            }
        },
        {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "spanId": "aaaaaaaaaaaaaaaa",
                                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                                    "name": "agent.solve",
                                    "startTimeUnixNano": "1",
                                    "endTimeUnixNano": "10",
                                    "attributes": [
                                        {
                                            "key": "openinference.span.kind",
                                            "value": {"stringValue": "AGENT"},
                                        }
                                    ],
                                },
                                {
                                    "spanId": "1111111111111111",
                                    "parentSpanId": "aaaaaaaaaaaaaaaa",
                                    "traceId": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                                    "name": "completion",
                                    "startTimeUnixNano": "2",
                                    "endTimeUnixNano": "9",
                                    "attributes": [
                                        {
                                            "key": "openinference.span.kind",
                                            "value": {"stringValue": "LLM"},
                                        }
                                    ],
                                },
                            ]
                        }
                    ]
                }
            ]
        },
    ]
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    explorer = await TraceExplorer.from_ref(ResourceRef(uri=path.resolve().as_uri()))
    session = await explorer.get_session_data("aaaaaa")

    assert session is not None
    turn = session.turns[0]
    assert [message.content for message in turn.messages or []] == [
        "Follow the instructions.",
        "Find the answer.",
    ]
    assert turn.response == "The answer is 42."
    assert turn.model == "provider/model"
    assert turn.token_counts == {"prompt": 20, "completion": 5, "cached": 10, "total": 25}
    assert turn.tool_calls is not None
    assert turn.tool_calls[0].function_name == "search"
    assert turn.tool_calls[0].arguments == '{"query":"answer"}'


async def test_database_rows_are_not_local_trace_inputs(tmp_path):
    path = tmp_path / "rows.json"
    path.write_text(json.dumps({"data": [{"span_id": "span", "kind": "LLM", "raw_attributes": "{}"}]}))
    with pytest.raises(ValueError, match="No spans"):
        await TraceExplorer.from_file(path)


def test_otlp_evaluator_keeps_generic_raw_evidence():
    from experimenter.experimenter.components.trace_explorer import Span, _span_from_otlp_record

    span = _span_from_otlp_record(
        {
            "spanId": "verifier",
            "traceId": "trace",
            "kind": "EVALUATOR",
            "input": "task",
            "output": "wrong answer",
            "score": 0,
            "attributes": {},
            "status": {"code": 2},
        }
    )
    assert type(span) is Span
    assert span.kind == "EVALUATOR"
    assert span.attributes == {"input.value": "task", "output.value": "wrong answer", "score": 0}


async def test_partial_native_span_keeps_missing_timing_evidence(tmp_path):
    path = tmp_path / "partial.json"
    path.write_text(json.dumps({"spans": [{"span_id": "abc", "trace_id": "def", "kind": "LLM", "name": "partial"}]}))
    explorer = await TraceExplorer.from_file(path)
    assert explorer.raw_spans[0].span_id == "abc"
    assert explorer.raw_spans[0].start_time == 0
    assert explorer.raw_spans[0].end_time == 0
    assert explorer.sessions[0].turns[0].span_id == "abc"


async def test_trace_reference_preserves_trial_identity_and_all_metric_sources(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"spans": [{"span_id": "root", "trace_id": "trace", "kind": "AGENT"}]}))
    contexts = [
        {"test_id": "task", "name": "reward", "value": 1.0, "passed": True},
        {"test_id": "task", "name": "accuracy", "value": 0.5, "passed": False},
        {"test_id": "task", "name": "verifier_score", "value": 0.25},
    ]
    explorer = await TraceExplorer.from_ref(ResourceRef(uri=path.as_uri(), metadata={"evaluation_contexts": contexts}))
    assert explorer.eval_result is not None
    assert explorer.eval_result.output == {"reward": 1.0, "accuracy": 0.5, "verifier_score": 0.25}
    assert explorer.eval_result.test_id == "task"
    assert explorer.task_name == "task"
    assert explorer.eval_result.passed is False
    assert [result["name"] for result in explorer.eval_result.results] == ["reward", "accuracy", "verifier_score"]
    exported = await explorer.get_eval_context()
    for removed in ("workspace", "ingested_at", "created_by", "evaluator_result_id", "data_type"):
        assert removed not in exported


async def test_trace_reference_keeps_metric_order_and_duplicate_names(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"spans": [{"span_id": "root", "trace_id": "trace", "kind": "AGENT"}]}))
    contexts = [{"name": "reward", "value": value} for value in (1, 0.25, 0.5)]
    explorer = await TraceExplorer.from_ref(ResourceRef(uri=path.as_uri(), metadata={"evaluation_contexts": contexts}))
    assert [context["value"] for context in explorer.eval_result.results] == [1, 0.25, 0.5]
    assert explorer.eval_result.output == {"reward": [1, 0.25, 0.5]}


async def test_trajectory_documents_are_not_span_inputs(tmp_path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"schema_version": "ATIF-v1.7", "agent": {"name": "agent"}, "steps": []}))
    with pytest.raises(ValueError, match="No spans"):
        await TraceExplorer.from_file(path)
