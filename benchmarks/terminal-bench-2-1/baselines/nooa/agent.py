# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
from typing import Annotated

from nooa import Agent, spec
from nooa.mcp import MCPManager
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

TRACE_PATH = Path(os.environ.get("TRACE_PATH", "/workspace/traces/trace.jsonl"))
TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
enable_tracing(exporters=[exporters.jsonl(trace_dir=str(TRACE_PATH.parent))])

model = os.environ["AUT_MODEL_NAME"]
reasoning_effort = os.environ.get("AUT_REASONING_EFFORT")
reasoning_options = (
    {"reasoning_effort": reasoning_effort, "allowed_openai_params": ["reasoning_effort"]} if reasoning_effort else {}
)
llm = CompletionClient(
    model=model,
    api_key=os.environ["INFERENCE_API_KEY"],
    api_base=os.environ.get("OPENAI_BASE_URL") or os.environ["INFERENCE_BASE_URL"],
    **reasoning_options,
)


class TerminalAgent(Agent, llm=llm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shell = ShellTools()
        mcp_config = Path("/app/.mcp.json")
        if mcp_config.exists():
            self.sidecar = MCPManager.create_from_server(
                "sidecar",
                mcp_file=mcp_config,
            )

    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> str: ...
