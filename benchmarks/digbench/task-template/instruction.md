<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<environment>
The game is hosted behind the `digbench-runtime` MCP server. It exposes exactly two tools:

- `start_game()` starts this task's single game session and returns the task description and initial state. Call it exactly once before making a move.
- `make_move(action)` submits exactly one action and returns the next state. The action must exactly match one entry in the latest `legal_actions` list.

The runtime records the authoritative state for the verifier. Do not call the external DiG-bench API, create another session, or attempt to access the verifier. Do not aggressively retry tool errors; the runtime handles transient API failures and rate limits. You may keep private notes in `/app`, but no output file is required.
</environment>

We are not going to tell you the rules of this game—you have to figure them out for yourself.

Levels, lives, and steps:

- The aim is to reach as high a level as possible and, ideally, complete the game.
- You advance levels by reaching certain states within the game. You must discover what these are.
- Within each level, you have a limited number of steps. If you run out of steps, you lose a life. If you lose all your lives, the game is over.
- It is also possible to lose a life by reaching certain states within the game.

Infer what each action does from how the state changes, experiment deliberately, and build on what you learn. Continue until the returned state has `done: true`.
