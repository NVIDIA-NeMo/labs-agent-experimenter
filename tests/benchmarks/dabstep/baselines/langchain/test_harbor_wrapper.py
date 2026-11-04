# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The LangChain adapter reports failed traces and preserves process evidence."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor import AgentContext

from benchmarks.dabstep.baselines.langchain import harbor_wrapper as wrapper


@pytest.mark.parametrize(
    "outcome",
    ["valid", "download", "missing", "empty", "no-spans", "malformed", "binary", "bad-tokens", "process-failure"],
    ids=lambda outcome: outcome,
)
async def test_trace_collection_and_process_evidence(
    outcome: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def download(remote: str, destination: str) -> None:
        if outcome == "download":
            raise OSError("download unavailable")
        if outcome == "missing":
            return
        attrs = [
            {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
            {"key": "llm.token_count.prompt", "value": {"intValue": "invalid" if outcome == "bad-tokens" else "12"}},
            {"key": "llm.token_count.completion", "value": {"doubleValue": 3.0}},
            {"key": "llm.token_count.prompt_details.cache_read", "value": {"intValue": "2"}},
        ]
        payload = {"resourceSpans": [{"scopeSpans": [{"spans": [{}, {"attributes": attrs}]}]}]}
        data = (
            b"\n"
            if outcome == "empty"
            else b"{}"
            if outcome == "no-spans"
            else b"invalid"
            if outcome == "malformed"
            else b"\xff"
            if outcome == "binary"
            else b"\n" + json.dumps(payload).encode()
        )
        (Path(destination) / "trace.jsonl").write_bytes(data)

    environment = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=int(outcome == "process-failure"), stdout="stdout", stderr="stderr"
            )
        ),
        download_dir=AsyncMock(side_effect=download),
        upload_file=AsyncMock(),
    )
    agent = wrapper.WrappedAgent(logs_dir=tmp_path / "logs", model_name="test-model")
    context = AgentContext()
    if outcome == "valid":
        await agent.run("question", environment, context)
        assert context.n_input_tokens == 12
        assert context.n_output_tokens == 3
        assert context.n_cache_tokens == 2
        assert context.metadata["trace_error"] is None
    elif outcome == "process-failure":
        with pytest.raises(RuntimeError, match="agent failed: stderr"):
            await agent.run("question", environment, context)
    else:
        with pytest.raises(RuntimeError, match="trace collection failed") as error:
            await agent.run("question", environment, context)
        assert error.value.__cause__ is not None
        assert context.metadata["trace_error"] in caplog.text
        assert (agent.logs_dir / "trace-error.txt").read_text().strip() == context.metadata["trace_error"]
    assert (agent.logs_dir / "stdout.txt").read_text() == "stdout"
    assert (agent.logs_dir / "stderr.txt").read_text() == "stderr"
    assert context.metadata["returncode"] == int(outcome == "process-failure")
    assert not Path(environment.download_dir.call_args.args[1]).exists()
    assert not environment.upload_file.call_args.args[0].exists()
    assert "/app/artifacts/*" in environment.exec.call_args.args[0]


@pytest.mark.parametrize("succeeds", [False, True], ids=["install-fails", "install-recovers"])
async def test_setup_retries_locked_install_without_uploading_credentials(
    succeeds: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "agent"
    folder.mkdir()
    for name in ("main.py", ".env", ".env.local", "output.log"):
        (folder / name).write_text("fixture")
    (folder / "helpers").mkdir()
    (folder / "__pycache__").mkdir()
    monkeypatch.setattr(wrapper, "AGENT_DIR", folder)
    monkeypatch.setattr(wrapper.asyncio, "sleep", AsyncMock())
    ok = SimpleNamespace(return_code=0, stdout="", stderr="")
    bad = SimpleNamespace(return_code=1, stdout="", stderr="installation failed")
    environment = SimpleNamespace(
        exec=AsyncMock(side_effect=[bad, ok] if succeeds else [bad] * 3),
        upload_file=AsyncMock(),
        upload_dir=AsyncMock(),
    )
    agent = wrapper.WrappedAgent(logs_dir=tmp_path / "logs")
    assert agent.name() == "dabstep-langchain"
    assert agent.version() == "1.0.0"
    if succeeds:
        await agent.setup(environment)
    else:
        with pytest.raises(RuntimeError, match="installation failed"):
            await agent.setup(environment)
    assert [call.args[0].name for call in environment.upload_file.call_args_list] == ["main.py"]
    environment.upload_dir.assert_awaited_once_with(folder / "helpers", "/app/helpers")
    assert all("uv sync --frozen" in call.args[0] for call in environment.exec.call_args_list)
