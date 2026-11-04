<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DiG-bench NOOA baseline

## Goal

Discover the unknown rules of a public DiG-bench text game and complete as many
levels as possible within the server-provided lives and step budgets.

## Scope

The agent plays exactly one Harbor-provided game session. It must not create
additional sessions, call the DiG-bench API directly, inspect verifier files, or
alter the task environment. It may keep private notes in its own `/app` workspace.

## Tools

- `digbench-runtime.start_game()` starts or resumes the single session and
  returns a task description plus the initial typed game state.
- `digbench-runtime.make_move(action)` submits one currently legal action and
  returns the next typed game state plus an `invalid_action` flag.
- NOOA `ShellTools` is available only for local scratch work.

The MCP runtime, not the agent, owns the DiG-bench token, retry policy, pacing,
call budget, session identity, and authoritative state log.

## Evaluation

Harbor reads the state recorded by the runtime and emits:

- `reward`: 1 for completing the game, otherwise 0;
- `levels_beaten`: number of levels cleared; and
- `progress`: fraction of the game's levels cleared.

Experimenter optimizes `progress`. Train and validation remain separate,
and the test split is reserved for the final baseline-versus-winner comparison.

Access requires a throwaway `DIGBENCH_API_TOKEN` and an inference credential.
The run-specific Harbor allowlist must include `api.digbench.ai` and the selected
model endpoint.
