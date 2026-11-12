<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Completed DABStep AutoSaddler runs

These three completed AutoSaddler optimizations use the LangChain baseline and
DeepSeek V4 Flash with high reasoning effort. Each selected winner was evaluated
on all 394 held-out tasks with three attempts per task (1,182 trials).
Their shared baseline scored **54.65%**, including 15 errored trials.

The repeats use an inline ETHOS requiring added analysis tools to be exposed
through the persistent Python REPL. The original uses the baseline revision's
ETHOS. The starting agent source and held-out task selection are shared;
the recorded configurations preserve this difference in optimization guidance.

| Run | Selected winner | Held-out reward | Gain over baseline | Errored trials |
| --- | --- | ---: | ---: | ---: |
| [Original](results/dabstep/20261106T085400Z-dabstep-blog-dabstep-langchain-autosaddler-cfbbe7c0/result.json) | agent-15 | 64.47% | +9.81 points | 42 |
| [Repeat 1](results/dabstep/20261109T140133Z-dabstep-blog-dabstep-langchain-autosaddler-repl-1-567665d1/result.json) | agent-3 | 70.90% | +16.24 points | 25 |
| [Repeat 2](results/dabstep/20261108T214422Z-dabstep-blog-dabstep-langchain-autosaddler-repl-2-68610fb5/result.json) | agent-8 | 60.49% | +5.84 points | 14 |

Rewards average all expected trials; errored trials contribute zero. All 1,182
trials are recorded for each winner. Completion does not mean an error-free run.
The records retain each run's configuration, candidate history, validation-based
winner selection, shared baseline evidence, and per-trial results. Held-out
rewards do not select or replace the recorded winners.

Original submission IDs:

- Original: `exp_f779add74c974273b7658a5f2e65462b`
- Repeat 1: `exp_1ad2c22b87b24f0988a1a17999223e10`
- Repeat 2: `exp_56ce5c46cb0949f3b711e7a8bbfb2bc4`

In-progress Codex runs are excluded from this publication.
