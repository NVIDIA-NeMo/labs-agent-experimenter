# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import contextlib
import os
import traceback
from pathlib import Path

import litellm

INFRASTRUCTURE_FAILURES = (
    ConnectionError,
    TimeoutError,
    litellm.APIConnectionError,
    litellm.AuthenticationError,
    litellm.InternalServerError,
    litellm.PermissionDeniedError,
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.Timeout,
)


async def run(instruction: str) -> None:
    from agent import Tau2Agent

    agent = Tau2Agent()
    try:
        await agent.solve(instruction=instruction)
    finally:
        with contextlib.suppress(Exception):
            await agent.llm.aclose()


def main() -> None:
    parser = argparse.ArgumentParser()
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt-file", type=Path)
    # Compatibility for the repository's legacy BaseAgent wrappers. New
    # BaseInstalledAgent candidates use --prompt-file instead.
    prompts.add_argument("--prompt", type=str)
    parser.add_argument("--trace-path", type=Path, default=Path("/workspace/traces/trace.jsonl"))
    args = parser.parse_args()

    os.environ["TRACE_PATH"] = str(args.trace_path)
    instruction = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    try:
        asyncio.run(run(instruction))
    except INFRASTRUCTURE_FAILURES:
        raise
    except Exception:
        # Agent failures remain visible to Experimenter while returning
        # control to Harbor so the verifier can score the task.
        traceback.print_exc()


if __name__ == "__main__":
    main()
