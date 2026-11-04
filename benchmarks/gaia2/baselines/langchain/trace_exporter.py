# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert OpenInference LangChain spans into NOOA-compatible traces."""

import json
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult


def _value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _attributes(values: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": key, "value": _value(value)} for key, value in values.items()]


_SPAN_KIND_CODES = {
    "INTERNAL": 1,
    "SERVER": 2,
    "CLIENT": 3,
    "PRODUCER": 4,
    "CONSUMER": 5,
}

_STATUS_CODES = {"UNSET": 0, "OK": 1, "ERROR": 2}


def _tool_result(output_value: Any) -> tuple[str, str, str | None]:
    """Extract stdout, tool-call ID, and error from an OpenInference tool result."""
    try:
        payload = json.loads(output_value) if isinstance(output_value, str) else output_value
    except json.JSONDecodeError:
        return str(output_value), "", None

    if not isinstance(payload, dict):
        return str(output_value), "", None
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        return str(output_value), "", None

    content = str(data.get("content", output_value))
    tool_call_id = str(data.get("tool_call_id") or "")
    error = content if data.get("status") == "error" else None
    return content, tool_call_id, error


class NooaExporter(SpanExporter):
    """Convert collected native LangChain spans directly to NOOA viewer OTLP."""

    synchronous = True

    def __init__(self, trace_dir: str | Path, *, agent_name: str) -> None:
        self.trace_dir = Path(trace_dir)
        self.agent_name = agent_name
        self._spans: list[Any] = []

    def export(self, spans: list[Any]) -> SpanExportResult:
        self._spans.extend(spans)
        return SpanExportResult.SUCCESS

    def flush(self) -> None:
        if not self._spans:
            return
        roots = [span for span in self._spans if not span.parent]
        root = next(
            (span for span in roots if span.attributes.get("openinference.span.kind") == "CHAIN"),
            roots[0] if roots else self._spans[0],
        )
        root_id = f"{root.context.span_id:016x}"
        generation_parents = {
            span.parent.span_id
            for span in self._spans
            if span.parent and span.attributes.get("openinference.span.kind") == "LLM"
        }
        resource = dict(root.resource.attributes)
        converted = [self._convert(span, root_id, generation_parents) for span in self._spans]
        body = {
            "resourceSpans": [
                {
                    "resource": {"attributes": _attributes(resource)},
                    "scopeSpans": [{"scope": {"name": "langchain"}, "spans": converted}],
                }
            ]
        }
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"{root_id}.006trace.jsonl"
        path.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
        self._spans.clear()

    def _convert(self, span: Any, generation_id: str, generation_parents: set[int]) -> dict[str, Any]:
        attrs = dict(span.attributes or {})
        kind = attrs.get("openinference.span.kind", "")
        span_id = f"{span.context.span_id:016x}"
        is_root = span.context.span_id == int(generation_id, 16)
        input_value = attrs.get("input.value", "")
        output_value = attrs.get("output.value", "")
        if kind == "CHAIN" and is_root:
            attrs.update({"openinference.span.kind": "AGENT", "agent.name": self.agent_name, "agent.method": "solve"})
            if input_value:
                attrs["agent.kwargs"] = json.dumps({"input": input_value})
            if output_value:
                attrs["agent.result"] = output_value
            name = "method"
        elif kind == "CHAIN" and span.context.span_id in generation_parents:
            attrs.update(
                {
                    "generation.id": generation_id,
                    "agent.name": self.agent_name,
                    "agent.method": "solve",
                    "generation.strategy": "WORKFLOW",
                }
            )
            if output_value:
                attrs["generation.result"] = output_value
            name = "generation"
        elif kind == "LLM":
            name = "acompletion"
        elif kind == "TOOL":
            tool_name = attrs.get("tool.name") or span.name
            stdout, tool_call_id, error = _tool_result(output_value)
            attrs.update(
                {
                    "execution.id": span_id,
                    "generation.id": generation_id,
                    "agent.name": self.agent_name,
                    "agent.method": "solve",
                    "input.value": json.dumps({"code": f"{tool_name}({input_value})"}),
                    "output.value": json.dumps({"stdout": stdout, "returned_value": None, "error": error}),
                }
            )
            if tool_call_id:
                attrs["tool_call_id"] = tool_call_id
            name = "code_execution"
        else:
            name = span.name
        status = {"code": _STATUS_CODES.get(span.status.status_code.name, 0)}
        if span.status.description:
            status["message"] = span.status.description
        converted = {
            "traceId": f"{span.context.trace_id:032x}",
            "spanId": span_id,
            "name": name,
            "kind": _SPAN_KIND_CODES.get(span.kind.name, 0),
            "startTimeUnixNano": str(span.start_time),
            "endTimeUnixNano": str(span.end_time or span.start_time),
            "attributes": _attributes(attrs),
            "status": status,
        }
        if span.parent:
            converted["parentSpanId"] = f"{span.parent.span_id:016x}"
        if span.events:
            converted["events"] = [
                {
                    "timeUnixNano": str(event.timestamp),
                    "name": event.name,
                    "attributes": _attributes(dict(event.attributes or {})),
                }
                for event in span.events
            ]
        return converted

    def shutdown(self) -> None:
        self.flush()
