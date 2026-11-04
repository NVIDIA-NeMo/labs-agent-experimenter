# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool executions must remain queryable after exporting LangChain traces."""

import importlib.util
import json
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.trace import Status, StatusCode

from experimenter.experimenter.components.trace_explorer import TraceExplorer


@pytest.mark.parametrize("failed", [False, True], ids=["successful-tool", "failed-tool"])
@pytest.mark.parametrize("named", [False, True], ids=["span-name-fallback", "explicit-tool-name"])
async def test_tool_execution_round_trip(failed: bool, named: bool, tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[5] / "benchmarks/dabstep/baselines/langchain/trace_exporter.py"
    spec = importlib.util.spec_from_file_location("dabstep_trace_exporter", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    exporter = module.NooaExporter(tmp_path)
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("langchain-tool-round-trip")
    result = "Permission denied" if failed else "/workdir"
    attributes = {
        "openinference.span.kind": "TOOL",
        "input.value": json.dumps({"command": "pwd"}),
        "output.value": result,
        "tool_call.id": "call-shell",
    }
    if named:
        attributes["tool.name"] = "shell"
    try:
        with tracer.start_as_current_span("LangGraph", attributes={"openinference.span.kind": "CHAIN"}):
            with tracer.start_as_current_span("shell", attributes=attributes) as tool:
                if failed:
                    tool.set_status(Status(StatusCode.ERROR, "shell failed"))
        exporter.flush()
        explorer = await TraceExplorer.from_file(next(tmp_path.glob("*.jsonl")))
        assert len(explorer.sessions) == 1
        session = explorer.sessions[0]
        turns = session.get_tool_turns()
        assert len(turns) == 1
        turn = turns[0]
        assert turn.tool_name == "shell"
        assert turn.tool_call_id == "call-shell"
        assert json.loads(turn.input) == {"command": "pwd"}
        assert turn.output == result
        assert turn.execution_id
        assert turn.generation_id == session.session_id
        assert turn.status == ("ERROR" if failed else "OK")
        assert turn.error == ("shell failed" if failed else None)
        assert session.get_error_turns() == ([turn] if failed else [])
    finally:
        provider.shutdown()
