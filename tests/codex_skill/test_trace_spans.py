# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SKILLS_ROOT = Path(__file__).parents[2] / "src" / "experimenter" / "skills" / "experimenter-codex"


def _module() -> Any:
    spec = importlib.util.spec_from_file_location("skill_trace_spans", SKILLS_ROOT / "scripts" / "trace_spans.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SPANS = _module()


def _span(name: str, start: int, **attributes: str) -> dict[str, Any]:
    return {
        "name": name,
        "startTimeUnixNano": str(start),
        "attributes": [
            {"key": key.replace("__", "."), "value": {"stringValue": value}} for key, value in attributes.items()
        ],
    }


def _write_trace(directory: Path) -> Path:
    """A NOOA CodeAct trace shaped like DABStep's: spans arrive out of start order."""
    spans = [
        _span(
            "code_execution",
            3_000_000_000,
            input__value=json.dumps({"code": "count fraud rows per ip_country"}),
            output__value=json.dumps({"stdout": "NL 2955"}),
        ),
        _span(
            "acompletion",
            2_000_000_000,
            openinference__span__kind="LLM",
            llm__reasoning_content="Fraud means has_fraudulent_dispute; count rows.",
            **{"llm__output_messages__0__message__tool_calls__0__tool_call__function__arguments": '{"code": "awk"}'},
        ),
        _span("tool_execution.return_result", 4_000_000_000, input__value='{"result": "A. NL"}', output__value="A. NL"),
        _span("method.solve", 1_000_000_000, input__value="question", output__value="A. NL"),
    ]
    path = directory / "traces" / "trace.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}) + "\n")
    return path


def test_spans_are_numbered_in_start_order_and_show_the_trajectory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _write_trace(tmp_path)

    assert SPANS.main([f"file://{trace.parent}"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[2] for line in lines] == [
        "method.solve:",
        "acompletion:",
        "code_execution:",
        "tool_execution.return_result:",
    ]
    assert "thinks: Fraud means has_fraudulent_dispute" in lines[1] and "calls: awk" in lines[1]
    assert "code: count fraud rows per ip_country | stdout: NL 2955" in lines[2]


def test_one_span_prints_in_full_and_an_out_of_range_index_names_the_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _write_trace(tmp_path)

    assert SPANS.main([str(trace), "--span", "2"]) == 0
    assert "count fraud rows per ip_country" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="0-3"):
        SPANS.main([str(trace), "--span", "9"])
