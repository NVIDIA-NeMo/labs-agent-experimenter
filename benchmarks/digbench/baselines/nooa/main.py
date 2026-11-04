# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for the DiG-bench NOOA baseline."""

import argparse
import asyncio
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--trace-path", type=Path, default=Path("/workspace/traces/trace.jsonl"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["TRACE_DIR"] = str(args.trace_path.parent)
    instruction = args.prompt_file.read_text(encoding="utf-8")
    from agent import DigbenchAgent

    asyncio.run(DigbenchAgent().solve(instruction))


if __name__ == "__main__":
    main()
