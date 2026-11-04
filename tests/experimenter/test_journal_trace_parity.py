# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differential coverage for full and journal-backed NOOA trace files."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pydantic import BaseModel

from experimenter.experimenter.components.trace_explorer import TraceExplorer

_TRACE_GENERATOR = textwrap.dedent(
    """
    import asyncio
    from pathlib import Path
    import sys

    from nooa import Agent, PredictStrategy, strategy
    from nooa.tracing import enable_tracing, exporters, flush_traces, set_session, shutdown_traces
    from nooa.unifiedllm import CompletionClient, RetryConfig


    trace_dir = Path(sys.argv[1])
    llm = CompletionClient(
        "openai/gpt-4o-mini",
        api_key="unused",
        mock_response={
            "id": "journal-parity-response",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '{"value":"journal parity response"}',
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 30,
                "completion_tokens": 5,
                "total_tokens": 35,
                "prompt_tokens_details": {"cached_tokens": 12},
            },
        },
    )
    failed_llm = CompletionClient(
        "openai/gpt-4o-mini",
        api_key="unused",
        mock_response=RuntimeError("deterministic provider failure"),
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    )


    class ParityAgent(Agent, llm=llm):
        @strategy(PredictStrategy())
        async def answer(self, question: str) -> str:
            \"\"\"Answer {question} with a short string.\"\"\"
            ...


    class FailureAgent(Agent, llm=failed_llm):
        @strategy(PredictStrategy())
        async def answer(self, question: str) -> str:
            \"\"\"Attempt to answer the question.\"\"\"
            ...


    async def main() -> None:
        enable_tracing(
            exporters=[
                exporters.jsonl(trace_dir),
                exporters.journal_file(trace_dir),
            ]
        )
        set_session("journal-ab")
        agent = ParityAgent()
        repeated_context = "The stable experimental context is intentionally long. " * 400
        for _ in range(6):
            result = await agent.answer(repeated_context)
            assert result == "journal parity response"
        try:
            await FailureAgent().answer(repeated_context)
        except Exception:
            pass
        else:
            raise AssertionError("the deterministic failure call unexpectedly succeeded")
        flush_traces()
        await llm.aclose()
        await failed_llm.aclose()
        shutdown_traces()


    asyncio.run(main())
    """
)


def _without_trace_path(value: BaseModel | None) -> object:
    assert value is not None
    dumped = value.model_dump(mode="json")
    if isinstance(dumped, dict):
        dumped.pop("trace_id", None)
    return dumped


@pytest.mark.asyncio
async def test_journal_and_full_exports_have_trace_explorer_parity_and_journal_is_smaller(
    tmp_path: Path,
) -> None:
    """Exercise real NOOA exporters and compare the TraceExplorer public interface."""
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", _TRACE_GENERATOR, str(tmp_path)],
        check=False,
        env=env,
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr

    full_path = tmp_path / "journal-ab.jsonl"
    journal_path = tmp_path / "journal-ab.nooa.jsonl"
    assert full_path.is_file()
    assert journal_path.is_file()

    full = await TraceExplorer.from_file(full_path)
    journal = await TraceExplorer.from_file(journal_path)

    full_sessions = await full.get_session_list()
    journal_sessions = await journal.get_session_list()
    assert [session.model_dump(mode="json") for session in journal_sessions] == [
        session.model_dump(mode="json") for session in full_sessions
    ]
    assert _without_trace_path(await journal.get_overview_data()) == _without_trace_path(await full.get_overview_data())
    saw_failed_call_with_input = False
    saw_cached_tokens = False
    for session in full_sessions:
        journal_data = await journal.get_session_data(session.session_id)
        full_data = await full.get_session_data(session.session_id)
        assert journal_data.model_dump(mode="json") == full_data.model_dump(mode="json")
        if full_data.session.status != "OK":
            saw_failed_call_with_input = any(turn.turn_type == "llm" and turn.messages for turn in full_data.turns)
        saw_cached_tokens = saw_cached_tokens or any(
            (turn.token_counts or {}).get("cached") == 12 for turn in full_data.turns
        )
    assert saw_failed_call_with_input
    assert saw_cached_tokens

    full_size = full_path.stat().st_size
    journal_size = journal_path.stat().st_size
    assert journal_size < full_size
    reduction = 100 * (1 - journal_size / full_size)
    print(f"trace A/B size: full={full_size} bytes, journal={journal_size} bytes, reduction={reduction:.1f}%")
