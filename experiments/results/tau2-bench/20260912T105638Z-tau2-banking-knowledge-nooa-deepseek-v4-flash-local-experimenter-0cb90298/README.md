<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Tau Banking Knowledge: retrospective baseline test

The missing September 12 baseline test was evaluated on October 2, 2026:
**7/28 tasks (25.00%)**, versus the recorded winner `agent-9` at
**10/28 (35.71%)**. The resulting dashboard delta is **+10.71 percentage points**.
All 28 trials were observed and scored, with zero infrastructure exceptions,
missing trials, or retries. Scoring is the mean over 28 expected trials.

This is a retrospective comparison using the user-approved hosted DeepSeek
substitution, not an exact reproduction of historical local serving. The baseline
used `openai/nvidia/deepseek-ai/deepseek-v4-flash` at
`https://inference-api.nvidia.com/v1/`; the winner retains its original local
DeepSeek model and configuration. User simulation and assertions retained
`openai/nvidia/nvidia/nemotron-3-ultra`.

The unchanged baseline source, pinned registry, task source commits and exact
28-task test manifest were verified. Execution used the historical platform
commit `2f70b8202995ba0dc7c906b47333b15804c19682`, Harbor 0.20.0, NOOA
0.0.11.dev73 at `8c5e614a796089643978e7f38f13197ec8392dc2`, and LiteLLM
1.97.0, with frozen dependencies, one attempt, concurrency 30, and agent/verifier
timeout multipliers 1.0. No optimization, train, or validation evaluation ran.
Pinned task Dockerfiles include floating OS and some Python dependencies, so
historical runtime image identity cannot be asserted.

[baseline-test-20261002.json](baseline-test-20261002.json) contains the verified
summary, per-task rewards and usage, source/task/result checksums, and hashes and
sizes of all 28 retained JSONL traces. Raw traces and trial outputs remain on the
execution host under this checkout's ignored `tmp/tau-baseline-preflight/evaluation/`.
They are not published because raw Harbor configurations can contain credentials.
The evaluation took 1706.27 seconds. Input/output/cache tokens total
49,798,192 / 1,060,519 / 36,017,152; cache is included in input.

Only the missing `agent-0` test evaluation is added to the original result's
candidate history. Winner selection, other evaluations, source pins, run identity,
and original optimizer-export digests are retained. The new evidence is hashed
separately under `artifacts.additive_evidence_sha256`. Dashboard provenance
identifies the evaluation date, hosted model, and comparison limitation.
The Tau approaches remain grouped in one overview section using
`baseline_mode: per-run`: Experimenter uses this 25.00% baseline, while the
September 15 Codex control keeps its own 14.29% baseline. Each approach displays
its own baseline and delta in both the overview chart and table.
