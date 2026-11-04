# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the standalone DABstep baseline."""

import argparse
import asyncio
import os
from pathlib import Path


def main() -> None:
    """Read the task instruction and execute the NOOA agent."""
    parser = argparse.ArgumentParser()
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt-file", type=Path)
    prompts.add_argument("--prompt", type=str)
    parser.add_argument("--trace-path", type=Path, default=Path("/workspace/traces/trace.jsonl"))
    args = parser.parse_args()
    os.environ["TRACE_PATH"] = str(args.trace_path)
    instruction = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    from agent import DABstepAgent

    asyncio.run(DABstepAgent().solve(instruction))


if __name__ == "__main__":
    main()
