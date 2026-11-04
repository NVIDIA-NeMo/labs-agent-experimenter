#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""List the spans of one trial's OTLP trace, numbered in start order.

A trial's ``trace`` points at OTLP JSON lines (``resourceSpans`` → ``scopeSpans`` →
``spans``). They hold the whole trajectory: each LLM turn's reasoning and tool calls,
every executed code block with its stdout, and the returned answer. The index printed
here is the ``failure_point.span_index`` an analysis cites.

    trace_spans.py <trace file, directory or file:// URI>           # one line per span
    trace_spans.py <trace> --span 7                                 # everything in span 7, with its span_id
    trace_spans.py <trace> --width 400                              # longer gists
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

# Bookkeeping attributes that say nothing about the agent's decisions.
_NOISE_PREFIXES = ("harness.time.", "llm.cost.", "llm.tools.", "llm.input_messages.", "llm.token_count.")


def _value(raw: dict[str, Any]) -> Any:
    if "arrayValue" in raw:
        return [_value(item) for item in raw["arrayValue"].get("values", [])]
    if "kvlistValue" in raw:
        return {item["key"]: _value(item["value"]) for item in raw["kvlistValue"].get("values", [])}
    return next(iter(raw.values()), None)


def _files(target: str) -> list[Path]:
    if target.startswith("file://"):
        target = unquote(urlparse(target).path)
    path = Path(target)
    if path.is_dir():
        return sorted(path.rglob("*.jsonl"))
    if path.is_file():
        return [path]
    raise SystemExit(f"no trace at {path}")


def load_spans(target: str) -> list[dict[str, Any]]:
    """Every span in the trace, sorted by start time, with attributes decoded."""
    spans: list[dict[str, Any]] = []
    for file in _files(target):
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            for resource in json.loads(line).get("resourceSpans", []):
                for scope in resource.get("scopeSpans", []):
                    for span in scope.get("spans", []):
                        attributes = {item["key"]: _value(item["value"]) for item in span.get("attributes", [])}
                        spans.append({**span, "attributes": attributes})
    spans.sort(key=lambda span: int(span.get("startTimeUnixNano") or 0))
    return spans


def _decoded(text: Any, key: str) -> Any:
    if isinstance(text, str) and text.startswith("{"):
        try:
            return json.loads(text).get(key, text)
        except (json.JSONDecodeError, AttributeError):
            return text
    return text


def gist(span: dict[str, Any]) -> str:
    """What the span did, in the agent's own words, code or output."""
    attributes = span["attributes"]
    kind = attributes.get("openinference.span.kind")
    parts: list[str] = []
    if kind == "LLM":
        if attributes.get("llm.reasoning_content"):
            parts.append(f"thinks: {attributes['llm.reasoning_content']}")
        for key, value in attributes.items():
            if key.startswith("llm.output_messages.") and key.endswith(".tool_call.function.arguments"):
                if ".message.tool_calls." in key:
                    parts.append(f"calls: {_decoded(value, 'code')}")
            elif key.startswith("llm.output_messages.") and key.endswith(".message_content.text"):
                if value and value.strip() and value != attributes.get("llm.reasoning_content"):
                    parts.append(f"says: {value}")
    elif span.get("name") == "code_execution":
        parts.append(f"code: {_decoded(attributes.get('input.value'), 'code')}")
        output = _decoded(attributes.get("output.value"), "stdout")
        parts.append(f"stdout: {output}")
    elif "input.value" in attributes or "output.value" in attributes:
        parts.append(f"in: {attributes.get('input.value')}")
        parts.append(f"out: {attributes.get('output.value')}")
    status = span.get("status") or {}
    if status.get("code") in (2, "STATUS_CODE_ERROR"):
        parts.append(f"ERROR: {status.get('message', '')}")
    return " | ".join(" ".join(str(part).split()) for part in parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", help="trace file, directory of .jsonl files, or file:// URI")
    parser.add_argument("--span", type=int, help="print every attribute of this span, untruncated")
    parser.add_argument("--width", type=int, default=240, help="gist characters per line in the listing")
    args = parser.parse_args(argv)

    spans = load_spans(args.trace)
    if not spans:
        print(f"{args.trace}: no spans", file=sys.stderr)
        return 1
    if args.span is not None:
        if not 0 <= args.span < len(spans):
            raise SystemExit(f"span {args.span} is out of range; the trace has {len(spans)} spans (0-{len(spans) - 1})")
        span = spans[args.span]
        print(f"[{args.span}] {span.get('name')}")
        print(f"--- span_id\n{span.get('spanId')}")
        for key, value in span["attributes"].items():
            if not key.startswith(_NOISE_PREFIXES):
                print(f"--- {key}\n{value}")
        return 0
    start = int(spans[0].get("startTimeUnixNano") or 0)
    for index, span in enumerate(spans):
        offset = (int(span.get("startTimeUnixNano") or 0) - start) / 1e9
        text = gist(span)
        if len(text) > args.width:
            text = text[: args.width] + "…"
        print(f"[{index}] +{offset:.1f}s {span.get('name')}: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
