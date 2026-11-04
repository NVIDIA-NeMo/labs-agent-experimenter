<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# The harness: the `experimenter` MCP server

Every evaluation, build review and task shell goes through the tools of the trusted
`experimenter` MCP server, which the user runs with `experimenter codex serve`. It runs
outside your sandbox and holds what you must not: Docker, the network, the held-out
validation split and the agent under test's credentials. Your shell has none of them and
cannot read the held-out split. There is no writable `/tmp` either: write scratch files
under `$TMPDIR`.

| Operation | Tool | Notes |
|---|---|---|
| Evaluate a whole split | `evaluate` (`split`, `candidate`, `name`) | Returns at once; then `wait`. Validation is always evaluated whole. |
| Evaluate train tasks only | `evaluate` (`split: "train"`, `candidate`, `name`, `tasks`) | A train subset (such as the round's batch); never a review substitute. |
| Wait for evaluations | `wait` (`timeout_sec`: 1500) | Blocks until none runs; call again on `"waited": "timeout"`. Each completed evaluation's `result.result_path` is the result to record with `state_io.py --evaluation-result`. |
| Evaluation status | `status` | Lists every running evaluation under `running`, and `evaluations_used` / `max_evaluations`. Never poll it in a loop: use `wait`. |
| Build review pass | `review` (`candidate`, `pass_number`) | Runs in the harness, up to about 30 minutes; call again with the same arguments on `"waited": "timeout"`. |
| Open a train-task shell | `task_shell_open` (`task`, optional `candidate`) | Returns `{"shell": "<handle>"}`. With `candidate`, the shell holds a copy of that candidate as it is when the shell opens (the analyzer and the builder use this). Validation tasks are never available. |
| Run a command in it | `task_shell_exec` (`shell`, `command`, optional `timeout_sec`) | `timeout_sec` defaults to 120; pass 1800 for a full agent run. Output is capped at 30,000 characters per stream. |
| Close it | `task_shell_close` (`shell`) | Close every shell you open when your role ends. |
| Close every role's idle shell | `task_shell_close` (`all`: true) | Round runner and run driver only; keeps the harness's review shells and any shell used in the last 35 minutes. |

A tool that fails is reported in its result; a harness call that will not start is never a
reason to reject a build. If every tool fails to connect, the harness has stopped: stop and
tell the user to restart `experimenter codex serve`, then continue the loop where you were.
