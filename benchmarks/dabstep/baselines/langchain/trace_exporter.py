# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct LangChain-to-NOOA 0.0.6 trace exporter."""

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


class NooaExporter(SpanExporter):
    """Convert collected native LangChain spans directly to NOOA viewer OTLP."""

    synchronous = True

    def __init__(self, trace_dir: str | Path) -> None:
        self.trace_dir = Path(trace_dir)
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
        children = {
            span.parent.span_id
            for span in self._spans
            if span.parent and span.attributes.get("openinference.span.kind") == "LLM"
        }
        resource = dict(root.resource.attributes)
        converted = [self._convert(span, root_id, children, root.name) for span in self._spans]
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

    def _convert(self, span: Any, generation_id: str, generation_parents: set[int], agent_name: str) -> dict[str, Any]:
        attrs = dict(span.attributes or {})
        kind = attrs.get("openinference.span.kind", "")
        span_id = f"{span.context.span_id:016x}"
        is_root = span.context.span_id == int(generation_id, 16)
        input_value = attrs.get("input.value", "")
        output_value = attrs.get("output.value", "")
        if kind == "CHAIN" and is_root:
            attrs.update({"openinference.span.kind": "AGENT", "agent.name": "DABstepAgent", "agent.method": "solve"})
            if input_value:
                attrs["agent.kwargs"] = json.dumps({"input": input_value})
            if output_value:
                attrs["agent.result"] = output_value
            name = "method"
        elif kind == "CHAIN" and span.context.span_id in generation_parents:
            attrs.update(
                {
                    "generation.id": generation_id,
                    "agent.name": "DABstepAgent",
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
            attrs.update(
                {
                    "tool.name": attrs.get("tool.name") or span.name,
                    "execution.id": span_id,
                    "generation.id": generation_id,
                }
            )
            name = span.name
        else:
            name = span.name
        status = {"code": int(span.status.status_code.value)}
        if span.status.description:
            status["message"] = span.status.description
        out = {
            "traceId": f"{span.context.trace_id:032x}",
            "spanId": span_id,
            "name": name,
            "kind": int(span.kind.value),
            "startTimeUnixNano": str(span.start_time),
            "endTimeUnixNano": str(span.end_time),
            "attributes": _attributes(attrs),
            "status": status,
        }
        if span.parent:
            out["parentSpanId"] = f"{span.parent.span_id:016x}"
        return out

    def shutdown(self) -> None:
        self.flush()
