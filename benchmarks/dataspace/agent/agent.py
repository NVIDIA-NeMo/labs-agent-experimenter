# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic NOOA CodeAct baseline for heterogeneous Dataspace workspaces."""

import os
from typing import Annotated

from nooa import Agent, CodeActStrategy, spec, strategy
from nooa.config import CodeActConfig
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

enable_tracing(exporters=[exporters.jsonl(trace_dir=os.environ.get("TRACE_DIR", "/workspace/traces"))])
reasoning = os.environ.get("AUT_REASONING_EFFORT")
llm = CompletionClient(
    model=os.environ["AUT_MODEL_NAME"],
    api_key=os.environ.get("INFERENCE_API_KEY"),
    api_base=os.environ["INFERENCE_BASE_URL"],
    drop_params=True,
    **({"reasoning_effort": reasoning, "allowed_openai_params": ["reasoning_effort"]} if reasoning else {}),
)


class DataspaceAgent(Agent, llm=llm):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.shell = ShellTools(cwd="/mnt/workspace")

    @strategy(CodeActStrategy(config=CodeActConfig(cell_timeout=240.0, max_iterations=300)))
    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> None:
        """Analyze local files and write the complete result table.

        Inspect `/mnt/workspace` recursively before choosing tools. Prefer pandas or
        SQLite for structured data and text extraction for PDFs. Use `show()` only for
        media that requires visual inspection; extract selected video frames rather
        than inlining whole videos. Never use the network or inspect `/tests`.
        Write exactly one rectangular UTF-8 CSV to `/mnt/output/prediction.csv`, then
        parse it once to confirm it is valid and answers the requested granularity.
        """
        self.context["tools"] = (
            "Available utilities include pandas, pyarrow, numpy, pdfplumber, pymupdf, "
            "pypdf, opencv, pillow, sqlite3, ffmpeg, tesseract, poppler, jq, and ripgrep. "
            "Read /opt/dataspace/TOOLS.md for the exact runtime contract."
        )
        ...
