<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Analyze a candidate's failures

Read `../state-schema.md` first.

## Inputs

- `label`: the candidate to analyze.
- Its `candidates/<label>.json` (rewards, trial ids) and the trace/output for
  each trial you select (step 1).
- The peers' train results (the other survivors' `candidates/*.json`).
- `max_trials` and `max_divergent_pairs` (loop inputs).
- For each failing trial's task, its **rationale** `analysis/rationales/<task_id>.json`
  (the public steps a correct agent takes, produced by the
  rationalizer subagent before you run). It is the compass for the trace: the
  decisive `failure_point` is usually where the trace first departs from it — a
  step skipped, a value read from the wrong place, a calculation the rationale
  does differently. Cite the rationale step the trace should have taken.

  If a task has no rationale file, no reference solution is available. Continue the
  analysis using the task, trace, metric contract and inspected source; skip the reference
  comparison. Do not require or fabricate a reference solution, or infer that the task is
  unsolvable because the reference is missing. State any limits on what the available
  evidence establishes.
- A live task environment for each selected trial's task, backed by your candidate:
  `task_shell_open` (`task`: the trial's `task_id`, `candidate`: `<label>`) returns
  `{"shell": "<handle>"}`, `task_shell_exec` (`shell`, `command`) runs a command in it, and
  `task_shell_close` (`shell`) closes it (see `../harness.md`). Use it for in-task commands:
  the task's data and documentation exist only there. Starting a task shell is expensive,
  so reuse one shell for the complete inspection of a trial instead of closing and
  reopening it while you follow the same evidence chain, and close every shell you open
  before you finish.

## Steps

1. **Select the trials to analyze**:
   between one and `max_trials` trials from the candidate's `train` (or `insight`)
   channel, each with a concrete, evidence-based `selection_reason` naming the objective
   shortfall that makes it useful. Prefer trials where an objective metric is
   low relative to the others or is the clearest evidence of why the
   objective is not improving; where status/error shows the evaluator did not
   complete cleanly; where the trace reference is missing or unloadable; and
   where outputs or resources suggest repeated failures across task ids.
   Always select at least one trial. If no objective shortfall is apparent, select the most
   informative representative trial and explain why it is worth inspecting; a successful
   trial does not require inventing a failure. Regression metrics are guardrails: never
   select a trial only because one is low. Select every failing trial, up to `max_trials`:
   the `analysis` check requires all of them (a reliability rule that keeps the triage from
   skipping a failure).

   For **each** selected trial,
   read its trace/output and the relevant source file(s) in
   `agents/<label>/`. Inspect that directory before making any claim about source
   availability or a source-level cause: never claim that no agent files were available
   unless the directory listing or a required file read actually failed, and report that
   concrete failure instead. If the inspected source has no causal evidence, say so plainly;
   do not infer a source-level cause merely because the trace failed. The trial's `trace` is a `ResourceRef` pointing at the
   traces the harness exported under `eval-and-optimize/results/`. These are OTLP JSON lines
   holding the full trajectory — every LLM turn's reasoning and tool call,
   every executed code block with its stdout, and the returned answer. Read
   them with `python eval-and-optimize/scripts/trace_spans.py <trace uri>`
   (one numbered line per span) and `--span <N>` for one span in full; that
   number is the `span_index` you cite. When the trial's answer has the right
   values but scored 0, compare its exact rendering with the rationale's final
   answer (separators, spacing, order, precision, units) before diagnosing the
   calculation: verifiers parse strings. When `trace` is `null`,
   Harbor collected none, so diagnose from `status`, `error`, `outputs`,
   `resources`, `metrics`, and `metadata` instead of assuming a file layout.
   Static train task definitions live under `datasets.train` (loop inputs);
   validation stays private and must not be read (see the held-out note in
   `../state-schema.md`: the sandbox refuses every read of it). For each failing trial write a **diagnostic**:
   `task_context` (requested result, relevant data, correctness rule),
   `summary` (actual vs expected result and the direct behavior that caused
   the mismatch), `failure_point` (the decisive pass-blocking decision, not
   an earlier exploratory step, as an **object**
   `{"span_index": <int>, "observation": "<the concrete command, calculation,
   predicate or conclusion at that span>", "mistake": "<the exact incorrect
   rule, aggregation or assumption>"}` — never a plain string; `null` only
   when the trace gives no span to point at), and
   `root_cause` (two to four evidence-backed sentences on *why* the agent
   made that decision). For every problematic span, ask why, given what the agent knew at
   that point; inspect the model input and context at the decisive span when needed to
   distinguish missing information from information that was available but not followed.
   Read each failing trial's own trace: every diagnostic
   names that trial's decisive span and wording. Copying one diagnosis across
   trials fails the `analysis` check; a mechanism several trials share goes in
   a failure cluster instead.
2. **Name the cause, not the missing repair.** If the governing rule was
   present in the agent's context and it did not follow or apply it, say
   exactly that. A missing validation, exhaustive check, safeguard, helper, or
   procedure is a *possible repair*, not the root cause — unless the trace
   shows the rule was genuinely unavailable and that specific omission caused
   the error. Bad: "The agent did not validate empty-list behavior." Good:
   "The empty-list rule in `manual.md` was in the agent's context, but it did
   not apply it when constructing the predicate."

   Preserve the exact semantics from the task or rationale. Do not replace a specific
   operation with a near-synonym: for example, distinguish per-transaction truncation to
   cents from rounding to cents, and state whether an operation occurs per transaction or
   after aggregation.
3. **Separate agent-logic failures from mechanical errors.** Environment,
   infrastructure, evaluation, or tool failures that aren't the agent's
   reasoning go under `mechanical` with an `issue_type`; they are not
   proposal material.
4. **Cluster by causal mechanism, not by domain or by a shared weakness.**
   "The plan is advisory and gets bypassed" over a fraud-field task and a
   fee-wildcard task is **two** clusters: one repair would not fix both
   wrong rules. An architectural weakness common to several failures is a
   possible repair strategy, recorded in the proposal's `shared_contract`
   when it truly owns them — never a reason to merge clusters here. Group failing tasks into
   one cluster only when *one* targeted change would fix every member.
   Differences in requested objective, population, units, predicate
   dimensions, or output contract mean separate clusters unless the traces
   show those differences are irrelevant to the same mechanism. A
   single-task cluster is fine and must still be listed; a cluster must never
   require task-specific branching in its fix. Order clusters by descending
   number of affected tasks.

   Build each cluster's `root_cause` from the diagnostics' `root_cause` only. A
   diagnostic's `summary` and `failure_point` may support `pattern`, but must never supply,
   broaden, narrow or replace the cluster's `root_cause`. A repeated failure mode is not
   evidence of a shared cause. For a one-task cluster, copy its diagnostic's `root_cause`
   verbatim. For a multi-task cluster, state the closest shared causal abstraction entailed
   by every member's `root_cause`; if those root causes support different mechanisms, emit
   separate clusters even when the downstream mistake is identical. Bad: "agent mishandles structured-data
   calculations" (`task-ranking`, `task-time-window`). Good: "missing
   denominator turns a requested rate into a count" (`task-ranking`) and
   "early filtering corrupts the monthly population" (`task-time-window`).
5. **Compare with peers.** If other survivors were analyzed this round, list
   tasks where one passed and another failed (`divergent_trials`: winner,
   loser, divergence point, the winner's insight, the loser's blind spot, the
   transferable lesson) and sets of tasks with complementary pass/fail
   patterns. Narrate at most `max_divergent_pairs` divergent pairs: for each task both you
   and a peer ran, take each metric's mean over the task's trials, sum the absolute
   differences over the metrics, and keep the pairs with the largest sum. When both traces
   exist, compare them to find the earliest turn where the reasoning diverged. When either
   is missing, infer the divergence from the per-metric differences and say in the entry
   that it is inferred, with no trace comparison; missing traces are never a reason to skip
   the pair.
6. Write the result as `analysis/round-<round_num>-<label>.json` (scratch,
   per survivor) in the `CandidateAnalysis` shape below. The loop merges these
   into `analysis/candidate-analyses.json` and renders
   `analysis/round-<round_num>.md` once every survivor is analyzed — don't
   merge here, so a subagent fan-out over survivors needs no write
   coordination on a shared file.
7. Run `python eval-and-optimize/scripts/check_records.py analysis <file> --max-trials <max_trials> --max-divergent-pairs <max_divergent_pairs>`
   on what you wrote, fix every problem it reports, and close every task shell you opened. In particular
   `failure_point` is an object, never a sentence.

## Format

`CandidateAnalysis` (see `../state-schema.md`). The two extra cluster
keys are extensions the `CandidateAnalysis` shape allows:

```json
{
  "agent_id": "agent-<N>",
  "aggregate_metrics": { "reward": 0.4 },
  "trial_analyses": [
    {
      "task_id": "...", "trial_id": "...",
      "selection_reason": "<why this trial merits analysis>",
      "metrics": { "reward": 0.0 },
      "diagnostic": {
        "trace_reference": "<trial.trace.uri or null>",
        "outcome": "FAILURE",
        "task_context": "...", "summary": "...",
        "failure_point": { "span_index": 12, "observation": "...", "mistake": "..." },
        "root_cause": "..."
      }
    }
  ],
  "failure_classification": {
    "clusters": [
      {
        "root_cause": "<one atomic, falsifiable causal mechanism>",
        "affected_tasks": ["..."],
        "pattern": "<what the tasks share and how it caused the failure>"
      }
    ],
    "mechanical": [ { "task_id": "...", "issue_type": "tool", "description": "..." } ]
  },
  "peer_comparison": { "divergent_trials": [], "complementary_patterns": [] }
}
```
