# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read NOOA journal trace files and restore their OpenInference payloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_JOURNAL_KEY = "nooaJournal"
_JOURNAL_FORMAT = "nooa.message_journal"
_JOURNAL_VERSION = 1


def read_trace_documents(path: str | Path) -> list[Any]:
    """Read JSON or JSONL trace documents and rehydrate NOOA journal calls.

    Ordinary OTLP files pass through unchanged. For a NOOA journal file, block
    records are resolved into each linked LLM span's ``input.value`` and
    ``output.value`` attributes. This gives existing OpenInference consumers one
    source-independent representation without expanding the durable artifact.
    """
    trace_path = Path(path)
    text = trace_path.read_text(encoding="utf-8")
    documents: list[Any] = []
    try:
        documents.append(json.loads(text))
    except json.JSONDecodeError:
        lines = text.splitlines()
        last_nonempty_index = max(
            (index for index, line in enumerate(lines) if line.strip()),
            default=-1,
        )
        for index, raw_line in enumerate(lines):
            line = raw_line.strip()
            if not line:
                continue
            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError as error:
                interrupted_journal_tail = (
                    trace_path.name.endswith(".nooa.jsonl")
                    and index == last_nonempty_index
                    and not text.endswith(("\n", "\r"))
                )
                if interrupted_journal_tail:
                    continue
                raise ValueError(f"Malformed JSONL record in {trace_path} at line {index + 1}") from error
    return rehydrate_journal_documents(documents)


def rehydrate_journal_documents(documents: list[Any]) -> list[Any]:
    """Restore journal-backed messages in OTLP span documents in place."""
    blocks: dict[str, str] = {}
    calls_by_span: dict[str, list[dict[str, Any]]] = {}

    for document in documents:
        for journal in _iter_journal_records(document):
            _validate_journal_record(journal)
            record_type = journal.get("type")
            if record_type == "blocks":
                for block in journal.get("blocks", []):
                    if not isinstance(block, dict):
                        continue
                    block_hash = block.get("hash")
                    content = block.get("content")
                    if not isinstance(block_hash, str) or not isinstance(content, str):
                        continue
                    previous = blocks.setdefault(block_hash, content)
                    if previous != content:
                        raise ValueError(f"Conflicting NOOA journal block: {block_hash}")
            elif record_type == "call":
                call = journal.get("call")
                if not isinstance(call, dict):
                    continue
                span_id = call.get("span_id")
                if isinstance(span_id, str) and span_id:
                    calls_by_span.setdefault(span_id, []).append(call)

    if not calls_by_span:
        return documents

    for document in documents:
        for span in _iter_otlp_spans(document):
            span_id = span.get("spanId") or span.get("span_id")
            calls = calls_by_span.get(str(span_id))
            if not calls:
                continue
            call = max(calls, key=lambda item: str(item.get("ts_end") or item.get("ts_start") or ""))
            _rehydrate_span(span, call, blocks)
    return documents


def _iter_journal_records(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, list):
        records: list[dict[str, Any]] = []
        for item in document:
            records.extend(_iter_journal_records(item))
        return records
    if not isinstance(document, dict):
        return []
    journal = document.get(_JOURNAL_KEY)
    return [journal] if isinstance(journal, dict) else []


def _validate_journal_record(journal: dict[str, Any]) -> None:
    journal_format = journal.get("format")
    version = journal.get("version")
    if journal_format != _JOURNAL_FORMAT or version != _JOURNAL_VERSION:
        raise ValueError(f"Unsupported NOOA journal trace format: format={journal_format!r}, version={version!r}")


def _iter_otlp_spans(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, list):
        spans: list[dict[str, Any]] = []
        for item in document:
            spans.extend(_iter_otlp_spans(item))
        return spans
    if not isinstance(document, dict):
        return []

    spans = []
    for resource_spans in document.get("resourceSpans", []):
        if not isinstance(resource_spans, dict):
            continue
        for scope_spans in resource_spans.get("scopeSpans", []):
            if not isinstance(scope_spans, dict):
                continue
            spans.extend(span for span in scope_spans.get("spans", []) if isinstance(span, dict))
    return spans


def _resolve_block(block_hash: Any, blocks: dict[str, str]) -> str:
    if isinstance(block_hash, str) and block_hash in blocks:
        return blocks[block_hash]
    return f"<missing block: {block_hash}>"


def _resolve_image(value: str) -> Any:
    try:
        decoded = json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value
    return decoded if isinstance(decoded, (dict, list)) else value


def _resolve_message(raw: Any, blocks: dict[str, str]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    message = dict(raw)

    parts = message.pop("parts", None)
    if isinstance(parts, list) and "content" not in message:
        content: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "block_hash" in part:
                content.append(_resolve_block(part["block_hash"], blocks))
            elif "text" in part:
                content.append(str(part["text"]))
        message["content"] = "".join(content)

    reasoning_hash = message.pop("reasoning_content_hash", None)
    if reasoning_hash is not None and "reasoning_content" not in message:
        message["reasoning_content"] = _resolve_block(reasoning_hash, blocks)

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        resolved_calls: list[Any] = []
        for raw_call in tool_calls:
            if not isinstance(raw_call, dict):
                resolved_calls.append(raw_call)
                continue
            call = dict(raw_call)
            raw_function = call.get("function")
            if isinstance(raw_function, dict):
                function = dict(raw_function)
                arguments_hash = function.pop("arguments_hash", None)
                if arguments_hash is not None and "arguments" not in function:
                    function["arguments"] = _resolve_block(arguments_hash, blocks)
                call["function"] = function
            resolved_calls.append(call)
        message["tool_calls"] = resolved_calls

    image_hashes = message.pop("image_hashes", None)
    if isinstance(image_hashes, list) and "images" not in message:
        message["images"] = [_resolve_image(_resolve_block(block_hash, blocks)) for block_hash in image_hashes]
    return message


def _attribute_map(span: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    raw_attributes = span.setdefault("attributes", [])
    if isinstance(raw_attributes, dict):
        return raw_attributes, True
    attributes = {
        item["key"]: item.get("value")
        for item in raw_attributes
        if isinstance(item, dict) and isinstance(item.get("key"), str)
    }
    return attributes, False


def _set_attribute(span: dict[str, Any], key: str, value: Any) -> None:
    attributes, dictionary_shape = _attribute_map(span)
    if key in attributes:
        return
    if dictionary_shape:
        attributes[key] = value
        return
    if isinstance(value, bool):
        encoded = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    else:
        encoded = {"stringValue": str(value)}
    span["attributes"].append({"key": key, "value": encoded})


def _rehydrate_span(span: dict[str, Any], call: dict[str, Any], blocks: dict[str, str]) -> None:
    raw_input_messages = call.get("input_skeleton")
    raw_output_messages = call.get("output_messages")
    input_messages = [
        message
        for raw in (raw_input_messages if isinstance(raw_input_messages, list) else [])
        if (message := _resolve_message(raw, blocks)) is not None
    ]
    output_messages = [
        message
        for raw in (raw_output_messages if isinstance(raw_output_messages, list) else [])
        if (message := _resolve_message(raw, blocks)) is not None
    ]
    _set_attribute(span, "input.value", json.dumps({"messages": input_messages}, separators=(",", ":")))
    _set_attribute(span, "output.value", json.dumps({"messages": output_messages}, separators=(",", ":")))

    reasoning = [str(message["reasoning_content"]) for message in output_messages if message.get("reasoning_content")]
    if reasoning:
        _set_attribute(span, "llm.reasoning_content", "\n".join(reasoning))

    model = call.get("model")
    if model:
        _set_attribute(span, "llm.model_name", str(model))
    tokens = call.get("tokens")
    if isinstance(tokens, dict):
        for name in ("prompt", "completion"):
            value = tokens.get(name)
            if isinstance(value, int):
                _set_attribute(span, f"llm.token_count.{name}", value)
        cached = tokens.get("cached")
        attributes, _ = _attribute_map(span)
        cached_keys = {
            "llm.token_count.prompt_details.cache_read",
            "llm.token_count.cached",
        }
        if isinstance(cached, int) and cached_keys.isdisjoint(attributes):
            _set_attribute(span, "llm.token_count.prompt_details.cache_read", cached)
        prompt = tokens.get("prompt")
        completion = tokens.get("completion")
        if isinstance(prompt, int) and isinstance(completion, int):
            _set_attribute(span, "llm.token_count.total", prompt + completion)
