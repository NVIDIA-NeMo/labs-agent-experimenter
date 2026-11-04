# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt-file", type=Path)
    # Compatibility for the repository's legacy BaseAgent wrappers. New
    # BaseInstalledAgent candidates use --prompt-file instead.
    prompts.add_argument("--prompt", type=str)
    parser.add_argument("--trace-path", type=Path, default=Path("/app/traces/trace.jsonl"))
    args = parser.parse_args()

    os.environ["TRACE_PATH"] = str(args.trace_path)
    instruction = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    from agent import DABstepAgent

    try:
        asyncio.run(DABstepAgent().solve(instruction))
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
