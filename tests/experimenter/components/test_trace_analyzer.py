# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from nooa import build_prompt_data
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from experimenter.entities import ResourceRef, Task, TrialResult
from experimenter.experimenter.components.rationale import Rationale
from experimenter.experimenter.components.trace_analyzer import TraceAnalyzer, TraceOverview
from experimenter.experimenter.components.trace_explorer import TraceExplorer


def _execution(code: str) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        finish_reason="tool_calls",
        parts=(ToolCall(id="analyze", name="execute_python", arguments=json.dumps({"code": code})),),
    )


@pytest.mark.parametrize("empty_reference", [False, True], ids=["missing-reference", "empty-reference"])
async def test_trace_analysis_completes_and_caches_without_reference(tmp_path: Path, empty_reference: bool) -> None:
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(
        json.dumps(
            {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "spanId": "abc",
                                        "traceId": "def",
                                        "name": "llm",
                                        "attributes": {"openinference.span.kind": "LLM"},
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
        )
        + "\n"
    )
    agent_path = tmp_path / "agent"
    agent_path.mkdir()
    task = Task(id="task-1", inputs={"instruction": "Return 42."})
    trial = TrialResult(id="trial-1", task_id=task.id, status="completed", trace=ResourceRef(uri=trace_path.as_uri()))
    model = FakeLLMClient(
        scripted_responses=[
            _execution(
                "assert rationale.task_name == task.id\n"
                "assert rationale.steps == []\n"
                "trace_overview = await trace.get_overview_data()\n"
                "assert trace_overview is not None\n"
                "return_result(result=StepAnalysis(\n"
                "    trajectory_summary='The trace is available, but a correct reference solution is unavailable.',\n"
                "    decision_points=[],\n"
                "))"
            ),
            _execution(
                "assert analysis.decision_points == []\n"
                "return_result(result=Diagnostic(\n"
                "    outcome='FAILURE',\n"
                "    summary=analysis.trajectory_summary,\n"
                "    failure_point=None,\n"
                "    root_cause='The available trace does not establish a specific causal error.',\n"
                "))"
            ),
        ]
    )
    analyzer = TraceAnalyzer(experiment_dir=tmp_path, llm=model)
    rationale = Rationale(task_name=task.id) if empty_reference else None

    diagnostic = await analyzer.run(
        trial=trial, task=task, source=agent_path, load_trace=TraceExplorer.from_ref, rationale=rationale
    )

    assert diagnostic.trace_reference == trial.trace.uri
    assert diagnostic.summary == "The trace is available, but a correct reference solution is unavailable."
    assert diagnostic.failure_point is None
    assert diagnostic.root_cause == "The available trace does not establish a specific causal error."
    assert model.call_count == 2
    assert len(list((tmp_path / "eval-and-optimize" / "cache").glob("trace-analysis-*.json"))) == 1
    assert not list((tmp_path / "eval-and-optimize" / "cache").glob("reference-trajectory-*.json"))

    cached = await analyzer.run(
        trial=trial, task=task, source=agent_path, load_trace=TraceExplorer.from_ref, rationale=rationale
    )

    assert cached == diagnostic
    assert model.call_count == 2


async def test_trajectory_prompt_explains_missing_reference(tmp_path: Path) -> None:
    analyzer = TraceAnalyzer(experiment_dir=tmp_path, llm=FakeLLMClient())
    prompt = await build_prompt_data(
        analyzer.analyze_trajectory,
        trace=TraceExplorer(trace_id="trace-1", sessions=[]),
        trial=TrialResult(id="trial-1", task_id="task-1", status="completed"),
        task=Task(id="task-1"),
        overview=TraceOverview(
            outcome=None, status="completed", number_of_sessions=0, total_turns=0, errors_present=False, metrics={}
        ),
        rationale=Rationale(task_name="task-1"),
        agent_path=tmp_path,
    )
    instructions = " ".join(prompt.task_prompt.split())

    assert "no reference solution is available. Continue analysis" in instructions
    assert "skip reference comparison" in instructions
    assert "Do not require or fabricate a reference solution" in instructions
    assert "or infer that the task is unsolvable because the reference is missing" in instructions
