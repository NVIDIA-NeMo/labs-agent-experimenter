# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
    prompts.add_argument("--prompt")
    parser.add_argument("--trace-path", type=Path, default=Path("/workspace/traces/trace.jsonl"))
    args = parser.parse_args()

    os.environ["TRACE_PATH"] = str(args.trace_path)
    instruction = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    from agent import Gaia2Agent

    try:
        asyncio.run(Gaia2Agent().solve(instruction))
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
