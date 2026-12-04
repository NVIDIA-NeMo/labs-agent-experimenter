# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the generated GAIA2 sidecar inside its pinned ARE image."""

import json
import runpy
import sys
import trace
from pathlib import Path


def check_turns() -> None:
    """Verify native follow-ups wait for user delivery and retain manual time."""
    runtime = Path("/task/environment/are-sidecar")
    sys.path.insert(0, str(runtime))
    server = runpy.run_path(str(runtime / "are_mcp_server.py"))
    environment = server["env"]
    execute = server["_execute_are_tool"]
    wait = server["are_wait_for_notification"]

    def last_request() -> str:
        response = json.loads(execute("AgentUserInterface__get_last_message_from_user", {}))
        return response["result"]["content"]

    try:
        assert last_request() == "First request"
        wait(timeout_seconds=20)
        assert last_request() == "First request", "A follow-up arrived before its prerequisite delivery"
        execute("AgentUserInterface__send_message_to_user", {"content": "First request completed"})
        wait(timeout_seconds=2)
        assert last_request() == "Second request"
        assert environment.time_manager.is_paused
        wait(timeout_seconds=20)
        assert last_request() == "Second request", "The second turn was skipped"
        execute("AgentUserInterface__send_message_to_user", {"content": "Second request completed"})
        wait(timeout_seconds=2)
        assert last_request() == "Third request"
        assert environment.time_manager.is_paused
        print("Native turn ordering and the manual clock passed")
    finally:
        environment.stop()


if __name__ == "__main__":
    tracer = trace.Trace(count=True, trace=False, ignoredirs=[sys.prefix])
    tracer.runfunc(check_turns)
    results = tracer.results()
    runtime = "/task/environment/are-sidecar/gaia2_runtime.py"
    executed = {line for (filename, line), count in results.counts.items() if filename == runtime and count}
    # CPython's module prologue has line 0, which is not a source statement.
    statements = {line for line in trace._find_executable_linenos(runtime) if line > 0}
    assert not (statements - executed), f"Uncovered runtime lines: {statements - executed}"
    print("GAIA2 runtime coverage: 100%")
