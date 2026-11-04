# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baseline NOOA agent under test for the DataSpace benchmark.

DataSpace gives the agent one analytical question and one heterogeneous workspace
(CSV, JSON, SQLite, Markdown, PDF, video) and scores exactly one artifact: a
rectangular UTF-8 ``prediction.csv``. This agent is deliberately generic — it owns no
DataSpace-specific solver, retrieval, schema-linking, or document-QA logic. It gets a
shell, a Python CodeAct loop, and the multimodal ``show()`` builtin, and everything
else is left for the Experimentalist to discover.
"""

import os
from typing import Annotated

from nooa import Agent, CodeActStrategy, spec, strategy
from nooa.tools import ShellTools
from nooa.tracing import enable_tracing, exporters
from nooa.unifiedllm import CompletionClient

enable_tracing(
    exporters=[
        exporters.jsonl(trace_dir=os.environ.get("TRACE_DIR", "/workspace/traces/")),
    ]
)

# Container paths, mirroring the generated Harbor task and upstream DataSpace.
WORKSPACE_PATH = os.environ.get("DATASPACE_WORKSPACE", "/mnt/workspace")
PREDICTION_PATH = os.environ.get("DATASPACE_PREDICTION", "/mnt/output/prediction.csv")


# A multimodal model is required: 384 of 410 DataSpace tasks carry PDFs and 189 carry
# video. The benchmark run configuration supplies it as a LiteLLM-qualified
# AUT_MODEL_NAME (for example, openai/gcp/google/gemini-3.7-flash).
def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be supplied by the benchmark run configuration")
    return value


model = _required_env("AUT_MODEL_NAME")
reasoning_effort = os.environ.get("AUT_REASONING_EFFORT")
reasoning_options = (
    {"reasoning_effort": reasoning_effort, "allowed_openai_params": ["reasoning_effort"]} if reasoning_effort else {}
)
llm = CompletionClient(
    model=model,
    api_key=_required_env("INFERENCE_API_KEY"),
    api_base=_required_env("INFERENCE_BASE_URL"),
    **reasoning_options,
)


class Codeact(Agent, llm=llm):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.shell = ShellTools()

    @strategy(CodeActStrategy())
    async def solve(self, instruction: Annotated[str, spec(max_string=None)]) -> None:
        """Answer the analytical question and write the result table.

        Explore the workspace, integrate the evidence, and write the complete answer
        as CSV to the contracted output path before returning.
        """
        self.context["workspace"] = (
            f"The task workspace is at {WORKSPACE_PATH}. Start by listing it recursively "
            f"to see which modalities are present; the mix differs per task. Read "
            f"knowledge.md first when one exists — it documents the schema and column "
            f"semantics. Relevant evidence is usually spread across several files and "
            f"several formats, and some files are decoys."
        )
        self.context["output_contract"] = (
            f"Write exactly one rectangular UTF-8 CSV to {PREDICTION_PATH}. Nothing else "
            f"is scored. The answer is correct only if the complete table matches: every "
            f"required row, no extra rows, one value per cell. Header text and column "
            f"order are not scored, so do not agonise over naming. Row order matters only "
            f"when the question implies an ordering. Numeric values are compared with a "
            f"per-task tolerance, so emit full precision rather than rounding, and do not "
            f"add thousands separators, currency symbols, or percent signs."
        )
        self.context["tooling"] = (
            "The image provides python3 with pandas, pyarrow, numpy, pdfplumber, pymupdf, "
            "pypdf, opencv, and pillow, plus the sqlite3, ffmpeg, tesseract (eng and "
            "chi-sim), poppler-utils, jq, and ripgrep binaries. See /opt/dataspace/TOOLS.md. "
            "Prefer reading structured data with pandas or sqlite3 over shelling out."
        )
        self.context["multimodal"] = (
            "You are running on a multimodal model and can put media directly into your own "
            "context with the show() builtin:\n"
            "  from nooa.media import Image, File, Video\n"
            "  show(File.from_file('/mnt/workspace/doc/report.pdf'))   # PDF pages\n"
            "  show(Image.from_file('/mnt/workspace/img/chart.png'))   # image\n"
            "For PDFs, first try extracting text with pdfplumber or pymupdf — it is far "
            "cheaper and exact. Fall back to show(File...) when the content is a scan, a "
            "chart, or a table that text extraction mangles.\n"
            "For video, do NOT inline the whole file: a multi-megabyte clip becomes a much "
            "larger base64 payload and can exhaust your context. Extract the frames you "
            "need with ffmpeg and show() those instead, for example\n"
            "  ffmpeg -i clip.mp4 -vf fps=1/5 -q:v 2 /tmp/frame_%03d.jpg\n"
            "then show() the frames that matter. Videos in this benchmark are usually short "
            "briefings whose on-screen text carries the criteria you need; OCR via tesseract "
            "is an alternative when the text is dense."
        )
        self.context["language"] = (
            "Questions and data may be in Chinese or English, and a question may reference "
            "data written in the other language. Match values as they appear in the data."
        )
        self.context["method"] = (
            "Work incrementally: inspect before you aggregate, and check intermediate row "
            "counts against what the question implies. Before finishing, re-read the "
            "question and confirm the table you wrote answers exactly what was asked — "
            "right granularity, right filters, right grouping. Verify the file exists and "
            "parses as CSV."
        )
        ...
