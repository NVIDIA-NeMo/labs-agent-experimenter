# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the local GAIA2 baseline."""

import argparse
import asyncio
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--trace-path", type=Path, default=Path("/workspace/traces/trace.jsonl"))
    args = parser.parse_args()
    os.environ["TRACE_DIR"] = str(args.trace_path.parent)
    from agent import Gaia2Agent

    asyncio.run(Gaia2Agent().solve(args.prompt_file.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
