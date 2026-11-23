<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# State schema — `eval-and-optimize/`

Every role reads and writes the same on-disk tree, at
`<experiment_dir>/eval-and-optimize/`. This is the *only* loop state — there is
no database and no other loop state. `run.json` and every
`candidates/<label>.json` must stay valid as the Experimenter's `ExperimentRun` and
`Candidate` models (`experimenter.entities`): those models **reject any key they do
not define**, and `experimenter codex finalize`, `status` and the results dashboard
read these files with them.

```
eval-and-optimize/
├── run.json                       one ExperimentRun record
├── loop-inputs.md                 the loop inputs, written once by the run driver; every round runner reads them
├── agents/
│   ├── agent-0/                   baseline, copied from agent_source unchanged
│   ├── agent-1/                   candidate 1's full working directory
│   └── agent-N/
├── candidates/
│   ├── agent-0.json                one Candidate record per built/committed candidate
│   └── agent-N.json
├── proposals/
│   └── round-N/
│       └── proposal-agent-M.json   SCRATCH — consumed and deleted by the build skill
├── analysis/
│   ├── candidate-analyses.json     structured CandidateAnalysis per analyzed label
│   ├── rationales/<task>.json      cached per-task reference trajectory (Rationale)
│   ├── round-N-select.json         selector subagent's survivor pick {survivors, reasoning}
│   ├── round-N-terminate.json      terminator subagent's plateau judgment {stop, evidence}, when asked
│   ├── round-N-train-batch.json    the round's train batch {round, task_ids}, with max_train_batch_tasks
│   ├── round-N-goal.json           goal tree the trajectory scorers use in round N, with a trajectory_scorer
│   ├── scratch/                    SCRATCH — one trajectory-scorer output per (leaf, task), deleted after `goal_tree.py record`
│   ├── round-N.md                  merged root-cause analysis for the round
│   └── round-N-summary.md          the round runner's hand-over to the run driver; marks round N complete
├── rejections/
│   └── round-N.json                builds that failed before producing a candidate
├── builds/
│   └── agent-N.json                evidence and review passes behind one build
├── results/                        written by the harness: evaluation resources, build review results
├── review-requests/                written by the harness when a review pass starts
├── scripts/                        the skill's scripts, copied at Setup
└── OPTIMIZATION.md                 final report, written once at loop end
```

`agents/` is not inside `eval-and-optimize/` in this run: the candidate root is
`candidate_root` from the loop inputs (`<run_root>/workspace/agents`).

At fresh-run setup, copy every script in the skill's `scripts/` directory to
`eval-and-optimize/scripts/`. They are durable, stdlib-only assets; do not
recreate their state-write, reward conversion, ranking, termination or
record-checking logic ad hoc in each session.

**Check every analysis, proposal, build record, candidate record and
`architecture.md` you write** with
`python eval-and-optimize/scripts/check_records.py run|analysis|proposal|build|candidate|architecture <file>`
and fix what it reports before moving on. It enforces the structural rules of
the `CandidateAnalysis` and `CodeChange` records; a record that fails it is
invalid. A prose description of a field
is not enough to get its shape right — run the check.

## Identity: the label, not the id

A candidate's identity is its **immutable, run-scoped `label`** — `agent-0`,
`agent-1`, … Cross-run callers identify one by `(run_id, label)`.

Never derive lineage, ordering or file paths from anything else:

- `Candidate.ancestor` holds the parent's **label**, never its id.
- `Proposal.ancestor` likewise names a survivor's label.
- Any keying you do across candidates (fronts, survivor sets, evolution
  trees) keys on `label`.

Labels must match `^agent-[0-9]+$`, and are allocated **sequentially across
the whole run**, not per round (`runtime_layout.CANDIDATE_LABEL_PATTERN`).
A candidate's working directory is always `<candidate_root>/<label>/`.

**`agents/` throughout these skills means the candidate root**, the loop input
`candidate_root`: the directory the harness evaluates candidates from. Every
candidate record's `artifact.uri` is that directory's **absolute** `file://` URI.

`runtime_layout.REQUIRED_CANDIDATE_FILES` is `("main.py", "pyproject.toml",
"uv.lock")`: an agent tree that reaches a candidate directory without those
cannot be built or run by the standard runtime. Check for them after the
baseline copy and after each build fork, and fail early rather than
discovering it inside a task container.

## Run id

`run.json`'s `id` is minted once, at fresh-run Setup, as a UUID
(`python -c 'import uuid; print(uuid.uuid4())'`), and never changes: every
candidate's `run_id` is that value. Trial ids inside a reward channel come from the
harness's evaluation result; keep them as they are.

## `run.json` — one `ExperimentRun`

Every key `ExperimentRun` allows (no other key may appear; `check_records.py run` checks it):

```json
{
  "id": "<uuid, minted once>",
  "agent": "<agent_source from the loop inputs>",
  "config_snapshot": {
    "max_rounds": 15, "max_candidates": null, "max_survivors": 3, "max_proposals": 3,
    "min_rounds_before_stopping": 3, "terminator": "convergence",
    "max_train_batch_tasks": null, "train_batch_seed": 0, "max_fix_attempts": 2,
    "max_primary_change_units": null, "max_trials": 5, "max_divergent_pairs": 3,
    "objective_function": [{"name": "reward", "direction": "maximize", "target": null}],
    "regression_metrics": [], "max_evaluations": null, "trajectory_scorer": null,
    "candidate_root": "<candidate_root>"
  },
  "strategy": "experimenter-codex",
  "status": "running",
  "progress_completed": 0,
  "progress_total": 15,
  "progress_unit": "round",
  "progress_note": null,
  "runtime_metadata": {},
  "winner_agent": null,
  "summary": null
}
```

The loop's stop decision goes in `runtime_metadata.stop_reason` (there is no
top-level `stop_reason` key); `usage` is written by `experimenter codex finalize`.
`progress_unit` and `progress_total` come from the loop inputs: `candidate` and
`max_candidates` when the run has a candidate limit, otherwise `round` and `max_rounds`.
`progress_completed` counts completed rounds, or with `candidate` the candidates built so
far (baseline excluded).

`status` moves `running` → `completed` | `failed`. `winner_agent` and
`summary` are set only at finalize. Write via atomic replace (write to a
`.tmp` file in the same directory, then rename) — never a partial write, since
a crash mid-write must never leave `run.json` corrupt for resume to read.

The agent under test's credentials and network allowlist belong to the harness;
they never appear in your environment or in any record.

## `candidates/<label>.json` — one `Candidate`

Every key `Candidate` allows (no other key may appear; `check_records.py candidate` checks it):

```json
{
  "run_id": "<the ExperimentRun id>",
  "label": "agent-0",
  "ancestor": null,
  "generation": 0,
  "generated_from": { "ancestor": null, "description": "baseline: agent-under-test unchanged", "kind": "baseline", "payload": {} },
  "description": "baseline: agent-under-test unchanged",
  "artifact": { "uri": "file:///<absolute candidate_root>/agent-0", "description": "candidate working directory" },
  "rewards": {},
  "trajectory_detail": null,
  "killed_generation": null,
  "discarded": false
}
```

`generated_from` is a `Proposal`, embedded directly — see
"Proposal handoff" below for how it gets here. `rewards` is a `RewardMap`
a dict keyed by reward **channel** (`"train"`,
`"validation"`, `"validation-trajectory"`, `"insight"`), each value a
`RewardRecord`:

```json
"train": {
  "metrics": { "reward": 1.0, "shape_ok": 1.0 },
  "summary": null,
  "trials": [
    {
      "id": "<trial id from the harness's result>",
      "task_id": "...",
      "attempt": null,
      "status": "completed",
      "trace": { "uri": "file:///.../<trial>/traces", "description": "collected candidate traces" },
      "outputs": {},
      "resources": {},
      "metrics": { "reward": { "name": "reward", "value": 1.0, "metadata": {} } },
      "error": null,
      "metadata": {}
    }
  ],
  "metadata": {}
}
```

**Reward-channel write rule (replaces the runtime `RewardMap` write-guard,
which has no meaning in plain JSON): before writing a `rewards` entry, read
the candidate's current JSON. If the channel key you're about to write
already exists, stop — do not overwrite it.** A channel gets written exactly
once, by the skill phase that owns it (`evaluate` writes `train`/`validation`,
never re-touches a channel written by an earlier evaluate call for the same
candidate). If a re-run is genuinely needed, that's a bug in the calling
skill's resume logic, not something to paper over by overwriting.

The one exception is `validation-trajectory`, which only `goal_tree.py record` writes, together
with `trajectory_detail`. Every survivor is re-scored each round against the newest goal tree
and its new peers, so that channel holds the latest round's scores:
`{"metrics": {"aggregate": <weighted sum>, "<leaf id>": <mean over tasks>, ...}, "summary": null, "trials": [], "metadata": {}}`,
and `trajectory_detail[<leaf id>][<task id>] = {"reward": ..., "explanation": "..."}`. A
candidate with no scored group in a round gets no new record and keeps its previous channel.
Ranking and termination never read it; the selector and the proposer may read it as context.

When the harness's `wait` tool returns a completed evaluation, write the channel
with the copied helper rather than hand-assembling trial records:

```bash
python eval-and-optimize/scripts/state_io.py \
  --candidate eval-and-optimize/candidates/<label>.json \
  --evaluation-result <result.result_path from wait> \
  --channel train-or-validation
```

It keeps the harness's trials (with their trace references) as they are, maps the
aggregate and the error-aware metadata, atomically replaces the record, and refuses a
second channel write.

An evaluation that still fails after its retry, for any candidate but the baseline, is
recorded with `--failed <error type>` in place of `--evaluation-result`: the channel becomes
`{"metrics": {}, "summary": null, "trials": [], "metadata": {"infrastructure_error": "<error type>"}}`.
That candidate has no score, so `pareto_rank.py` reports it as missing an objective. A
baseline whose evaluation fails stops the run instead.

## How a channel's aggregate is scored

`RewardRecord.metrics` averages each metric over **every attempted trial**,
counting a failed trial as zero (`Evaluator.aggregate_results`). A crash or
infrastructure error therefore cannot raise a candidate's score by shrinking
the denominator. With no completed trial at all the aggregate is `{}` — not
zeros — and `pareto_rank.py` reports that candidate as missing an objective.

`metadata.trial_counts` and `metadata.reward_metrics` (`including_errors`,
`excluding_errors`) are kept alongside for diagnosis. Rank on the aggregate,
which already equals `including_errors`; treat a better `excluding_errors` that
came with more `errors` as a regression, not an improvement.

## The held-out split is outside your sandbox

The validation split is held out so it can score candidates that never saw it.
Codex's permission profile denies every read of it (and of the harness's files):
expect "Permission denied" or a refusal from the sandbox. **Do not treat that as a
problem to work around.** Stop reaching there and diagnose from the train split —
never construct a different path to the same data. Held-out data reaching a
candidate silently invalidates the run's selection signal, which is the one failure
this whole tree exists to prevent. The harness returns a validation evaluation's
scores, the agent's traces and its own artifacts, never the verifier's files.

## Proposal handoff — scratch file, consumed and deleted

`Proposal` is **not** independently persisted state in the
real system — it's a transient message from propose to build. This skill
family reproduces that with a scratch file instead of an in-memory handoff
(propose and build are separate skill invocations, possibly separate
subagents):

1. The propose role writes
   `eval-and-optimize/proposals/round-N/proposal-<new-label>.json`:
   ```json
   {
     "ancestor": "agent-0",
     "description": "<graph-level change: node/edge/prompt, no file paths>",
     "kind": "code-change",
     "payload": {
       "root_cause": "The agent underperforms because ...",
       "supporting_root_causes": ["<source diagnoses, preferably verbatim>"],
       "shared_contract": null,
       "expected_architecture": "flowchart TD\n  ...",
       "optimization_type": "add_concrete_method",
       "task_ids": ["..."]
     }
   }
   ```
   The `payload` must validate as a `CodeChange` record. In particular **`optimization_type`
   is required** and must be one of the `OptimizationType` values in `components/models.py`
   (`edit_method`, `edit_concrete_method`, `edit_tool`, `edit_skill`, `edit_context`,
   `edit_llm`, `edit_config`, `add_method`, `add_concrete_method`, `add_subagent`,
   `add_tool`, `add_llm`, `add_skill`, `remove_method`, `remove_concrete_method`,
   `remove_subagent`, `remove_tool`, `remove_llm`, `remove_skill`, `split_method`,
   `merge_method`, `make_method_concrete`, `make_method_abstract`). A proposal without it is
   unbuildable. The skill-family `evidence` key is the only extra; `CodeChange` ignores it.
2. The build role reads that file, builds the candidate, and —
   **only once the candidate is actually committed** (i.e. `candidates/<new-label>.json`
   is written) — embeds the proposal's content verbatim into the new
   candidate's `generated_from`, then **deletes the scratch proposal file**.
3. A build that **fails** (as opposed to being interrupted) appends a
   rejection record to `rejections/round-N.json` and deletes the scratch file
   — see "Build rejections" below.
4. **Resume rule**: a `proposals/round-N/*.json` file with no matching
   `candidates/*.json` *and* no rejection record means the build was
   interrupted. On resume, retry that build from the scratch proposal, replacing any
   partial `agents/<new-label>/` with a fresh fork — do not treat it as a second source
   of truth, and do not re-run propose to regenerate it.

## Build records — `builds/agent-N.json`

Written by the build role, started **before** the first edit and
appended after every review pass:

```json
{
  "label": "agent-3",
  "optimization_type": "add_concrete_method",
  "max_fix_attempts": 2,
  "target_task_ids": ["dabstep-1464"],
  "evidence": [ { "task_id": "dabstep-1464", "inspected": ["<datasets.train>/dabstep-1464/instruction.md", "fees.json rows 1-20"], "finding": "..." } ],
  "contract_coverage": [ { "dimension": "merchant_category_code", "status": "handled", "note": "..." }, { "dimension": "capture_delay", "status": "rejected", "note": "..." } ],
  "primary_change_units": 1,
  "review_passes": [
    { "pass": 1, "task_ids": ["dabstep-1464", "dabstep-0005"], "verdict": "defect", "observation": "...", "repair": "...", "repair_kind": "wiring", "tasks": [ { "task_id": "dabstep-1464", "answer": "...", "output_ok": false, "trajectory_finding": "...", "addresses_root_cause": false, "unit_executed": true, "result_used": false }, { "task_id": "dabstep-0005", "answer": "...", "output_ok": true, "trajectory_finding": "..." } ] },
    { "pass": 2, "task_ids": ["dabstep-1464", "dabstep-0005"], "verdict": "ready", "observation": "...", "repair": null, "tasks": [ { "task_id": "dabstep-1464", "answer": "...", "output_ok": true, "trajectory_finding": "...", "addresses_root_cause": true, "unit_executed": true, "result_used": true }, { "task_id": "dabstep-0005", "answer": "...", "output_ok": true, "trajectory_finding": "..." } ] }
  ]
}
```

It is the audit trail for the steps a coding agent can otherwise skip silently:
gathering task evidence before editing and inspecting every review pass.
`check_records.py build` validates it.

## Build rejections — `rejections/round-N.json`

A JSON list of `BuildRejection` records (`components/models.py`), one file per
round (`N` = the generation the failed build would have had, i.e. the
building round + 1 — the same number its candidate would have carried):

```json
[
  {
    "generation": 2,
    "description": "<the proposal's description>",
    "error_type": "BuildFailed",
    "reason": "<the specific diagnosis from the last attempt>",
    "ancestor": "agent-1"
  }
]
```

This is the only record that a proposal was tried and never became a
candidate. Each record is attached to its ancestor's evolution-tree node as
`rejection_feedback`, and the proposer reads it before
proposing again, so the same dead end isn't re-proposed round after round.
Read-modify-write the list atomically; parallel build subagents in one round
append to the same file, so re-read immediately before writing.

## `analysis/candidate-analyses.json` — structured, per candidate

A JSON object keyed by candidate **label**, each value one candidate's
structured analysis in the `CandidateAnalysis` shape:

```json
{
  "agent-1": {
    "agent_id": "agent-1",
    "aggregate_metrics": { "reward": 0.4 },
    "trial_analyses": [
      {
        "task_id": "...", "trial_id": "...", "selection_reason": "...",
        "metrics": { "reward": 0.0 },
        "diagnostic": {
          "trace_reference": "<trace uri or null>",
          "outcome": "FAILURE",
          "task_context": "<requested result, relevant data, correctness rule>",
          "summary": "<actual vs expected, and the direct behavior that caused it>",
          "failure_point": { "span_index": 12, "observation": "<command/calculation at that span>", "mistake": "<the exact wrong rule or assumption>" },
          "root_cause": "<2-4 evidence-backed sentences>"
        }
      }
    ],
    "failure_classification": {
      "clusters": [
        { "root_cause": "...", "affected_tasks": ["..."], "pattern": "..." }
      ],
      "mechanical": [
        { "task_id": "...", "issue_type": "environment|infrastructure|evaluation|tool", "description": "..." }
      ]
    },
    "peer_comparison": { "divergent_trials": [], "complementary_patterns": [] }
  }
}
```

This is what proposals are built from: the proposer works from each
survivor's structured analysis directly and is told *not* to first collapse
them into one merged narrative. Keep `agent_id` equal to its key. Write the
file atomically (temp file + replace), and merge rather than overwrite —
earlier rounds' entries stay.

## `analysis/round-N.md`

Freeform markdown, one per round, merged across that round's survivors from
their entries in `candidate-analyses.json`. It feeds the terminate skill's
qualitative check and the final report. Round completion on resume is read from
`round-N-summary.md`, not from this file: a round writes its analysis before it builds
and evaluates.

## `analysis/round-N-summary.md`

The round runner's last write for round N, at most 30 lines: survivors and the candidates
marked killed, each new candidate's label, ancestor, optimization type and scores, the best
validation score so far, the stop decision (`stop_reason` and evidence, or "continue"), and
problems the run driver should know. It is the only thing the run driver keeps from a round,
so it holds facts, not analysis. Round N is complete only when this file exists and the run
driver's checks in the loop skill's "Round cycle" pass.

## Resume

The loop opens an existing run if `run.json` exists and
`status != "completed"`. On resume:

1. Determine the last completed round: max N with `analysis/round-N-summary.md` present (in a
   run from before round summaries existed: max N with `analysis/round-N.md`).
2. Keep the files of round N+1 if it started: its round runner finishes it from them (its
   scratch proposals, agent directories, build records, candidates and
   `rejections/round-<N+2>.json`, since a round's failed builds are recorded under the
   generation they would have had). The run driver starts a round only after the previous
   round's summary, so nothing newer exists; if a later round's files do
   (`proposals/round-M/` for `M > N+1`, `rejections/round-M.json` for `M > N+2`, candidates
   with `generation > N+2` and their agent directories), delete them: stale rejection
   feedback would otherwise steer the resumed proposer with evidence from a round that no
   longer exists. Keep everything at or before round N untouched.
3. Continue the run driver's "Round cycle" from round N+1. A round that was started but has no
   summary is handed to a fresh round runner, which finishes it from its files.

Refuse to resume a `completed` run — start a new one instead.
