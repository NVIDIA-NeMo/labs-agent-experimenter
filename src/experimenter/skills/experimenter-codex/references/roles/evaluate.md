<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Evaluate a candidate

Run a candidate against a Harbor task split through the harness and record the resulting
reward channel on its candidate record. No LLM judgment: this is mechanical execution and
scoring, done by the round runner (or the run driver for the baseline), never by a role
subagent. Read `../state-schema.md` first; `../harness.md` lists the tools.

## Inputs

- `label`: the candidate to evaluate (e.g. `agent-1`).
- `channel`: the reward channel this evaluation writes (`"train"` or `"validation"`).

The harness evaluates `<candidate_root>/<label>` as it is when the evaluation starts, with
the agent under test's credentials and network allowlist, which never reach you.

## Reward-channel write rule

**Before evaluating, read `candidates/<label>.json`. If `rewards[channel]` already exists,
stop — do not re-run or overwrite it.** This channel is written exactly once per candidate.
If a caller genuinely needs to re-score (e.g. after a manual fix), that decision belongs to
the caller, made explicit — never silently re-run here.

The one standing exception is **batch mode** (`max_train_batch_tasks` in the loop inputs):
the round runner evaluates every survivor on the round's train batch and replaces its
`train` channel. Then pass the batch's `task_ids` as `tasks`, use the name
`<label>-train-round-<round_num>`, and record with `--replace`.

## Steps

1. Call the `evaluate` tool with `split` (the channel), `candidate` (the label) and `name`
   (`<label>-<channel>`). It starts the evaluation and returns at once. Start every
   evaluation of a phase before waiting, at most `max_concurrent_evaluations` at once.
2. Call `wait` (`timeout_sec` 1500) until it returns without `"waited": "timeout"`; it blocks
   until no evaluation is running, so never poll `status` in a loop. Each completed
   evaluation's state carries `result.result_path`; `status` lists every running one under
   `running`. On `failed`, read its `error`: an infrastructure failure is retried once under a
   new `name`, a candidate failure is recorded like any other result.
3. Record it with
   `python eval-and-optimize/scripts/state_io.py --candidate eval-and-optimize/candidates/<label>.json --evaluation-result <result_path> --channel <channel>`.
   That file is the full `EvaluationResult`; its trials are already entity-shaped and carry
   `trace` references to the exported artifacts under `eval-and-optimize/results/`, which is
   what the analyze phase reads.

   If the evaluation still fails after its one retry, so there is no result to record:
   - for the baseline (`agent-0`), stop and report the error; the run cannot continue
     without a baseline score, and resuming the same run retries it.
   - for any other candidate, record the failure and continue the round:
     `python eval-and-optimize/scripts/state_io.py --candidate eval-and-optimize/candidates/<label>.json --channel <channel> --failed <error type>`.
     It writes the channel as an empty result whose `metadata.infrastructure_error` names
     the failure's error type. The candidate then has no score:
     ranking reports it as missing an objective, and it cannot win.
4. Every call counts toward the run's evaluation ceiling when it has one (`status` shows
   `evaluations_used` / `max_evaluations`). Reuse a `name` only while the candidate is
   unchanged.
5. Validation is private: you get its scores, the agent's traces and its own artifacts,
   never task contents or verifier output, and task subsets are refused for it. Build review
   runs in the harness (`review`), never through `evaluate`.

**Never generate the candidate's answer yourself as a stand-in for running it.** The
harness runs the candidate's real entrypoint in the task's container, including any model
calls it makes; a score based on your own guess at the answer isn't a measurement of the
candidate at all.

## How the channel is scored

The aggregate averages each metric over **every attempted trial**, counting a failed trial
as zero, so errors can never raise a score; with no completed trial the aggregate is empty.
`metadata.trial_counts` and `metadata.reward_metrics` (`including_errors` /
`excluding_errors`) are kept for diagnosis. See "How a channel's aggregate is scored" in
`../state-schema.md`.
