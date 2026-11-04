# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coverage for resilient NOOA journal-file rehydration."""

import json
from pathlib import Path
from typing import Any

import pytest

from experimenter.experimenter.journal import (
    read_trace_documents,
    rehydrate_journal_documents,
)


def _journal(record_type: str, **payload: Any) -> dict[str, Any]:
    return {
        "nooaJournal": {
            "format": "nooa.message_journal",
            "version": 1,
            "type": record_type,
            "session_id": "session-1",
            **payload,
        }
    }


def _span_document(*, attributes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "1" * 32,
                                "spanId": "2" * 16,
                                "name": "completion",
                                "attributes": attributes
                                or [
                                    {
                                        "key": "openinference.span.kind",
                                        "value": {"stringValue": "LLM"},
                                    }
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }


def _span_attributes(document: dict[str, Any]) -> dict[str, Any]:
    span = document["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    return {attribute["key"]: attribute["value"] for attribute in span["attributes"]}


def test_missing_blocks_use_visible_placeholders_without_discarding_spans() -> None:
    documents = [
        _journal(
            "call",
            call={
                "span_id": "2" * 16,
                "input_skeleton": [{"role": "user", "parts": [{"block_hash": "sha256:missing-input"}]}],
                "output_messages": [
                    {
                        "role": "assistant",
                        "parts": [{"block_hash": "sha256:missing-output"}],
                        "reasoning_content_hash": "sha256:missing-reasoning",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "search",
                                    "arguments_hash": "sha256:missing-arguments",
                                }
                            }
                        ],
                        "image_hashes": ["sha256:missing-image"],
                    }
                ],
            },
        ),
        _span_document(),
    ]

    rehydrate_journal_documents(documents)

    attributes = _span_attributes(documents[-1])
    input_messages = json.loads(attributes["input.value"]["stringValue"])["messages"]
    output_messages = json.loads(attributes["output.value"]["stringValue"])["messages"]
    assert input_messages[0]["content"] == "<missing block: sha256:missing-input>"
    assert output_messages[0]["content"] == "<missing block: sha256:missing-output>"
    assert output_messages[0]["reasoning_content"] == "<missing block: sha256:missing-reasoning>"
    assert output_messages[0]["tool_calls"][0]["function"]["arguments"] == "<missing block: sha256:missing-arguments>"
    assert output_messages[0]["images"] == ["<missing block: sha256:missing-image>"]


def test_structured_images_are_decoded_and_existing_inline_fields_win() -> None:
    documents = [
        _journal(
            "blocks",
            blocks=[
                {"hash": "sha256:dict", "content": '{"url":"data:image/png;base64,abc"}'},
                {"hash": "sha256:list", "content": '["first","second"]'},
                {"hash": "sha256:scalar", "content": "42"},
                {"hash": "sha256:ignored", "content": "hashed value"},
            ],
        ),
        _journal(
            "call",
            call={
                "span_id": "2" * 16,
                "input_skeleton": [
                    {
                        "role": "user",
                        "image_hashes": ["sha256:dict", "sha256:list", "sha256:scalar"],
                    },
                    {
                        "role": "user",
                        "content": "inline content",
                        "parts": [{"block_hash": "sha256:ignored"}],
                        "reasoning_content": "inline reasoning",
                        "reasoning_content_hash": "sha256:ignored",
                        "images": [{"url": "inline image"}],
                        "image_hashes": ["sha256:ignored"],
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "tool",
                                    "arguments": "inline arguments",
                                    "arguments_hash": "sha256:ignored",
                                }
                            }
                        ],
                    },
                ],
                "output_messages": [],
            },
        ),
        _span_document(),
    ]

    rehydrate_journal_documents(documents)

    attributes = _span_attributes(documents[-1])
    messages = json.loads(attributes["input.value"]["stringValue"])["messages"]
    assert messages[0]["images"] == [
        {"url": "data:image/png;base64,abc"},
        ["first", "second"],
        "42",
    ]
    assert messages[1]["content"] == "inline content"
    assert messages[1]["reasoning_content"] == "inline reasoning"
    assert messages[1]["images"] == [{"url": "inline image"}]
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == "inline arguments"


def test_cached_tokens_do_not_add_a_second_alias() -> None:
    attributes = [
        {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
        {
            "key": "llm.token_count.prompt_details.cache_read",
            "value": {"intValue": "11"},
        },
    ]
    documents = [
        _journal(
            "call",
            call={
                "span_id": "2" * 16,
                "input_skeleton": [],
                "output_messages": [],
                "tokens": {"prompt": 20, "completion": 5, "cached": 11},
            },
        ),
        _span_document(attributes=attributes),
    ]

    rehydrate_journal_documents(documents)

    keys = _span_attributes(documents[-1])
    assert keys["llm.token_count.prompt_details.cache_read"] == {"intValue": "11"}
    assert "llm.token_count.cached" not in keys


def test_unknown_journal_version_is_rejected() -> None:
    record = _journal("manifest")
    record["nooaJournal"]["version"] = 2

    with pytest.raises(ValueError, match="Unsupported NOOA journal trace format"):
        rehydrate_journal_documents([record, _span_document()])


def test_malformed_interior_jsonl_record_reports_line_number(tmp_path: Path) -> None:
    path = tmp_path / "session.nooa.jsonl"
    path.write_text(
        json.dumps(_journal("manifest")) + "\n{" + "\n" + json.dumps(_span_document()) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"session\.nooa\.jsonl at line 2"):
        read_trace_documents(path)


def test_interrupted_final_journal_record_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "session.nooa.jsonl"
    manifest = _journal("manifest")
    path.write_text(json.dumps(manifest) + '\n{"nooaJournal":', encoding="utf-8")

    assert read_trace_documents(path) == [manifest]


def test_plain_jsonl_never_silently_ignores_a_malformed_final_record(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_text(json.dumps(_span_document()) + "\n{", encoding="utf-8")

    with pytest.raises(ValueError, match=r"session\.jsonl at line 2"):
        read_trace_documents(path)
