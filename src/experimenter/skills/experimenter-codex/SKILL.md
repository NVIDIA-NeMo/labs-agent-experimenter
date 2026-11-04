---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
name: experimenter-codex
description: Run the Experimenter optimization loop in this Codex session over a run that `experimenter codex prepare` laid out - baseline the agent, then repeatedly analyze failures, propose and build code changes, evaluate them through the run's harness, and select survivors, until the loop decides to stop.
triggers:
  - run the experimenter loop
  - experimenter-codex
  - start the prepared experimenter codex run
  - resume the experimenter codex run
not-for:
  - preparing a run, starting the harness or opening the session (use experimenter-codex-setup)
  - the standard Experimenter loop with its own model endpoints (use the experimenter skill)
compatibility: runs only inside a session opened by `experimenter codex start`, with the run's harness (`experimenter codex serve`) running.
maturity: draft
license: Apache-2.0
user-invocable: true
allowed-tools: [Bash, Read, Write, Edit, Agent]
---

# Experimenter loop (Codex)

This skill is the Experimenter's evolutionary loop, run by you and your subagents
instead of code. Its deterministic steps are scripts; each judgment is a subagent.

`<skill>` below means this skill's directory, the one holding this `SKILL.md`. Read
`<skill>/references/state-schema.md` first: every file the loop reads or writes is
defined there. `<skill>/references/harness.md` lists the harness's tools.

## Start

1. Read the loop inputs. `experimenter codex prepare` wrote them to the file your
   developer instructions name (`<run_root>/input/loop-inputs.md`); it holds every path and
   setting below that is in backticks (`run_root`, `experiment_dir`, `candidate_root`,
   `max_rounds`, ...).
   Use exactly those values. If you cannot find it, stop and tell the user this session was
   not opened by `experimenter codex start`.
2. Call the harness's `status` tool. If it fails to connect, stop and tell the user to run
   the loop inputs' "start the harness" command in another terminal.
3. Call `create_goal` with this objective: run the Experimenter loop in this skill to
   completion, so that `eval-and-optimize/run.json` has `status: "completed"`, a
   `runtime_metadata.stop_reason` that `check_records.py finalize` accepts, and a
   `winner_agent` whose candidate record exists. Only the loop's own stop decision
   completes this goal; a strong candidate does not. Do not set a token budget on it.
   Keep it active across turns and continue between rounds without asking. Mark it
   blocked only for a concrete technical impediment that persists after reasonable
   recovery attempts; a weak result, a failed hypothesis or a pending evaluation or review
   is not one.
4. You are the **run driver**: do Setup, Baseline, the Round cycle and Finalize below.

## Constraints (apply to every phase and every role)

1. Run the loop's own control logic only with this skill's scripts, the harness's tools and
   your subagents. The agent under test may use any framework; the harness runs it.
2. Never call an LLM independently of your own reasoning or a subagent you spawn in the
   loop's judgment steps (analyze, propose, the diversity pick in select, the qualitative
   check in terminate, code edits in build).

   This does **not** apply to the agent under test. It is a separate process the harness
   runs, with its own model calls. **Never generate its output yourself as a stand-in for
   running it**: that turns "did the candidate get it right" into "did the coding agent get
   it right" and invalidates every reward the loop records.
3. The validation split is held out. Never try to read or reconstruct it; the sandbox
   refuses every read of it. The one exception is the trajectory scorer: a trajectory-scorer
   subagent reads the validation trace files of its group that the harness returned, and
   nothing else from the validation split.
4. The skill's scripts are standard-library only. Run them with `python`; your shell has no
   network and no package index. Put scratch files under `$TMPDIR` or
   `eval-and-optimize/analysis/scratch`, and tell every subagent you spawn to do the same.

## Two levels: the run driver and one round runner per round

A loop written in code keeps nothing in a model's context between rounds. A single
agent thread that runs every round accumulates the whole run and gets compacted, and after a
compaction it forgets steps. So the loop runs on two levels:

- **The run driver** (this session's main thread, which holds the Goal) does Setup,
  Baseline, the round cycle and Finalize. It hands each round to a fresh **round runner**
  and keeps only that round's summary. It never does a round's work itself, never plays a
  role, and never reads traces, results, analyses or candidate code: its context must stay
  small for the whole run.
- **The round runner** is a subagent spawned fresh for one round (`fork_turns: "none"`). For
  that round it sequences the loop: it runs steps 0-9 of "Round" below, spawns the role
  subagents, runs the scripts, evaluations and record checks, and writes the round summary.
  It reads what it needs from the run's files, as the Resume procedure does; nothing from
  earlier rounds lives in its context.

Everything below that says "you" about sequencing a round, spawning roles and checking their
records is the round runner's job.

## Roles: the round runner sequences, every LLM role is a subagent

**The round runner sequences its round**: it runs the phases, the deterministic scripts and
evaluations, runs the record checks, and keeps `run.json`. **Every LLM role runs as its own
subagent** (`spawn_agent`), spawned fresh for each call with `fork_turns: "none"` and a
message holding the role's instructions (`<skill>/references/roles/<role>.md`, as an
absolute path), its exact inputs, the file(s) it must write, and these facts: the loop
inputs file, that every evaluation, review and task shell is a tool of the `experimenter`
MCP server (`<skill>/references/harness.md`), and that scratch files go under `$TMPDIR`. A
forked subagent (`fork_turns: "all"`) would inherit your whole history, which a role must
not see. Never perform a role's judgment yourself, never let one subagent play two roles,
and never accept a role's output on its word: run the check named in the table on what it
wrote.

Run independent role calls **concurrently**: the rationalizers, the analyzer per survivor
and the builder per proposal each start together, and you wait for all of them before the
next phase. Start a phase's evaluations together too, at most `max_concurrent_evaluations`
at once: `status` lists every running one under `running`, and `wait` returns each one's
result when it finishes. Single roles (terminator, selector, round analysis, proposer,
report) run alone. When a phase's subagents have all returned, call `task_shell_close` with
`all: true`: a role's task shells must close when the role ends, and subagents forget theirs
(one run leaked all 50 shell slots that way, and every later shell was refused). Only the
round runner and the run driver call it, never a role; it keeps the harness's review shells
and any shell used in the last 35 minutes. A build review runs in the harness and can take
up to about 30 minutes: it is never "stalled" before its builder's `review` call returns
`"waited": "timeout"`, and a pending review is never a reason to reject a build.

| Step | Kind | Here | Inputs you give it | It writes | You then run |
|---|---|---|---|---|---|
| The run, across rounds | code | **run driver** (main thread) | — | `run.json` setup and finalize | "Round cycle" checks |
| One round | code | **round runner subagent per round** (this skill, "Round") | `loop-inputs.md`, `round_num`, previous round summary | `run.json` progress, `analysis/round-<N>-summary.md` | "Round cycle" checks |
| Stop check: objective reached, convergence | code | `scripts/terminate.py` | `run.json`, `candidates/`, `analysis/round-<N-1>.md` | stdout decision | — |
| Stop check: qualitative plateau | LLM | **terminator subagent** (`roles/terminate.md`, "Qualitative plateau") — only when `terminate.py` says `qualitative_check` | `analysis/round-<N-1>.md`, objective and regression metrics | `analysis/round-<N>-terminate.json` `{"stop": bool, "evidence": "..."}` | — |
| Pareto ranking of the pool | code | `scripts/pareto_rank.py` | `candidates/`, objectives | stdout `ranked_pool` | — |
| Survivor pick for diversity | LLM | **selector subagent** (`roles/select.md`, "Survivor selection") — only when the live pool has more than one candidate | `ranked_pool`, `max_survivors`, round | `analysis/round-<N>-select.json` `{"survivors": [...], "reasoning": "..."}` | validate labels (below) |
| Evaluation | code | **you** (`roles/evaluate.md`) | — | reward channels | — |
| Rationale for a failing train task | LLM | **rationalizer subagent per failing train task without a cached rationale** (`roles/rationalize.md`) | task id | `analysis/rationales/<task>.json` | `check_records.py rationale --task-dir` |
| Candidate analysis | LLM | **analyzer subagent per survivor** (`roles/analyze.md`) | label, round, its train results, peers' train results, the rationales, `max_trials`, `max_divergent_pairs` | `analysis/round-<N>-<label>.json` | `check_records.py analysis` |
| Round analysis | LLM | **round-analysis subagent** (this skill, "Round analysis") | merged `candidate-analyses.json`, survivor labels, round | `analysis/round-<N>.md` | — |
| Proposals | LLM | **proposer subagent** (`roles/propose.md`) | survivors, round, `max_proposals`; it reads the tree with `evolution_tree.py` | `proposals/round-<N>/proposal-*.json` | `check_records.py proposal`, `proposals`, `unresolved` |
| Build | LLM | **builder subagent per proposal** (`roles/build.md`) | proposal file, new label, round | `agents/<label>/`, `builds/<label>.json`, `candidates/<label>.json` or a rejection | `check_records.py build`, `implementation`, `candidate --builds-dir` |
| Goal tree | LLM | **goal-tree subagent** (`roles/goal-tree.md`), mode `generate` or `update` — only with a `trajectory_scorer` | ethos, mode, round, latest tree, `analysis/round-<N>.md` | `analysis/round-<M>-goal.json` | `goal_tree.py check` |
| Trajectory grouping and aggregation | code | `scripts/goal_tree.py groups` / `record` | — | `validation-trajectory` channel, `trajectory_detail` | — |
| Trajectory scoring | LLM | **trajectory-scorer subagent per (leaf, task) group** (`roles/score-trajectories.md`) | one group from `goal_tree.py groups` | the group's `output` file | `goal_tree.py check-scores` |
| Winner | code | `scripts/pareto_rank.py --winner` | `candidates/`, objectives, regressions | stdout winner | — |
| Final report | LLM | **report subagent** (this skill, "Final report") | `candidates/`, `analysis/`, winner | `OPTIMIZATION.md` | — |

`roles/<role>.md` is `<skill>/references/roles/<role>.md`.

**Data passes between roles through files.** The durable store is the files in
`references/state-schema.md`. Where a role needs the evolution tree (selector, proposer,
round analysis, final report), the subagent reads it with `scripts/evolution_tree.py`
(`nodes`, `lineage`, `children`, `survivors`, `proposer-context`). Where a role needs a live
task environment (rationalizer, analyzer, proposer, builder), the subagent uses the
`task_shell_*` tools; the analyzer and the builder open them backed by their candidate. The
files under the train task directory hold only the instruction and verifier, not the data.

When a check fails, send the same subagent (`followup_task`) the check's output and the
instruction to fix its files, and re-run the check; after two failed fix attempts treat the
role's output as failed (an analysis that still fails is a protocol error to report; a
proposal is dropped, step 5; a build becomes a rejection; a rationale is deleted, and its
task is analyzed without one).

**Thread budget.** Codex runs at most `max_concurrent_subagents` subagents at once (loop
inputs). A round runner counts as one, so it keeps at most that number minus two of its own
subagents running and queues the rest. A round runner spawns role subagents only, never
helpers or coordinators that spawn further subagents.

**A role is done when its files pass the check, not when its subagent replies.** A
subagent's model call can hang after it has written and checked its files. Wait for a
subagent in bounded waits of at most 10 minutes, and after each one that times out, run the
role's check on the files it must write. If they pass, close the subagent and continue with
its output. If they are missing or failing, `status` shows no evaluation running for it, and
nothing under `eval-and-optimize/` has changed for 30 minutes, the subagent has stalled:
close it and spawn a fresh subagent for the same role, with the same inputs, once.

## Setup (run driver)

0. Copy the loop inputs file to `eval-and-optimize/loop-inputs.md` once (create the
   directory first), so each round runner reads the same inputs. On a resume it already
   exists; keep it.
1. If `eval-and-optimize/run.json` exists and its `status` is not `"completed"`: this is a
   **resume**. Follow the Resume procedure in `references/state-schema.md`, determine the
   last completed round, and continue the "Round cycle" at that round + 1 (a round runner
   finishes a round that was cut off mid-way from its files). If it is `"completed"`, tell
   the user the run is finished and that the loop inputs' "finalize the run" command writes
   its final records.
2. Otherwise, this is a **fresh run**. Create
   `eval-and-optimize/{candidates,proposals,analysis,rejections,builds,scripts}/`. Copy every
   script in `<skill>/scripts/` into `eval-and-optimize/scripts/`. Then write the initial
   `run.json` (atomic replace) **before** recording or evaluating the baseline, with exactly
   the keys in `references/state-schema.md`: a fresh UUID `id`, `agent` = `agent_source`,
   `strategy: "experimenter-codex"`, `status: "running"`, `progress_completed: 0`,
   `progress_total` and `progress_unit` exactly as the loop inputs give them (`candidate`
   with `max_candidates`, otherwise `round`), and a `config_snapshot` with every loop input
   that shapes the search — `max_rounds`, `max_candidates`, `max_survivors`,
   `max_proposals`, `min_rounds_before_stopping`, `terminator`, `max_train_batch_tasks`,
   `train_batch_seed`, `max_fix_attempts`, `max_primary_change_units`, `max_trials`,
   `max_divergent_pairs`, `objective_function`, `regression_metrics`, `max_evaluations`
   (null when unlimited), `trajectory_scorer`, `candidate_root` (null for every limit or
   step the run does not have). A resumed or audited run can only honour budgets it can read
   back. Run `check_records.py run eval-and-optimize/run.json`.

## Baseline (run driver, fresh run only)

Follow `references/roles/baseline.md`, then `references/roles/evaluate.md` on the baseline
against the validation split. If the baseline produced no value for any `objective_function`
metric, **stop and report the error** — nothing later in the loop can compare against a
baseline with no score.

The baseline's `train` channel is not required yet — it gets filled in round 0's
"train-evaluate survivors" step, same as any other survivor.

## Round cycle (run driver)

`round_num` starts at 0 (or the resumed round). While `max_rounds` is none or
`round_num < max_rounds` (a run without `max_rounds` ends through `max_candidates`, step 0b):

1. **Spawn the round runner** fresh, with `fork_turns: "none"`, and this message: "You are the
   round runner for round `<round_num>` of an Experimenter Codex run. Read
   `<skill>/SKILL.md` (sections 'Constraints', 'Two levels', 'Roles', 'Round'),
   `<skill>/references/state-schema.md` and `<skill>/references/harness.md`, and the loop
   inputs in `<experiment_dir>/eval-and-optimize/loop-inputs.md`. Run round `<round_num>`:
   steps 0-9 of 'Round'. The previous round's summary is
   `analysis/round-<round_num - 1>-summary.md` (none in round 0). If this round's files show
   it was started before, finish it from them. End after step 9." (Replace `<skill>` with
   this skill's absolute directory.)
2. **Wait for it** in bounded waits (at most 10 minutes each; a round takes an hour or more).
   After each wait that times out, look for `analysis/round-<round_num>-summary.md`: once it
   exists, do the checks in step 3 even if the runner has not returned (a subagent can hang
   after finishing), and close the runner when they pass.
3. **Check the round from its files** (read only these, with short commands such as a few
   lines of `python`):
   - `analysis/round-<round_num>-summary.md` exists, and so does the summary of every
     earlier round.
   - If the summary records no stop decision: `analysis/round-<round_num>.md` exists; every
     candidate built this round (`generation` = `round_num + 1`) has a `validation` reward
     channel, either with metrics or with `metadata.infrastructure_error` (an evaluation that
     failed twice); and the live candidates (no `killed_generation`) are exactly the
     survivors the summary names (the labels step 2 kept) plus this round's new candidates.
   - If any check fails, spawn a **fresh round runner** for the same round with the failed
     check in its message, then check again. Never repair a round's files yourself. After two
     fresh runners fail the same check, stop and report it.
4. Call `task_shell_close` with `all: true` once (it keeps shells still in use).
5. **Read the summary.** If it records a stop decision, go to Finalize with its
   `stop_reason`. Otherwise `round_num += 1` and continue.

Keep nothing else from a round. Do not read analyses, traces, results or candidate code: the
next round runner reads them itself.

## Round (round runner)

You run one round, `round_num`, with the inputs in `eval-and-optimize/loop-inputs.md`. A step
that says "go to Finalize" means: write the stop decision into the summary (step 9) and end;
the run driver finalizes. Never run Finalize yourself.

0. **Budget check (only when the run has `max_evaluations`; skip it otherwise).** `status`
   reports `evaluations_used` and `max_evaluations`. Estimate what one more round costs:
   train evaluations for survivors lacking them (every survivor with `max_train_batch_tasks`)
   and one validation per new candidate (build reviews run in task shells, not as
   evaluations). If a full round does not fit, **shrink it before you stop**: keep only the
   best survivor, build only the highest-priority proposal (`max_proposals` = 1 for this
   round), and validate it. Go to Finalize with
   `budget_exhausted` only when even that reduced round cannot finish — a round cut off
   mid-way leaves candidates without validation scores, which can never win. Record a
   reduced round in `progress_note`.

0b. **Candidate limit (only with `max_candidates`; checked before the stop check).** Run
   `python eval-and-optimize/scripts/candidate_budget.py --candidates-dir eval-and-optimize/candidates --max-candidates <max_candidates> --max-proposals <max_proposals>`.
   If it prints `stop: true`, go to Finalize with `stop_reason: "max_candidates"`. Otherwise
   its `max_proposals` is **this round's proposal cap**, used in step 5 instead of the
   input's `max_proposals`. Without `max_candidates`, the cap is `max_proposals`.

1. **Terminate?** Skip this step with `terminator: none`: then neither convergence nor a
   reached objective target stops the run. Otherwise run
   `python eval-and-optimize/scripts/terminate.py --run eval-and-optimize/run.json --candidates-dir eval-and-optimize/candidates --round <round_num> --prior-analysis eval-and-optimize/analysis/round-<round_num - 1>.md`
   (omit `--prior-analysis` in round 0). If it prints `stop: true`, go to Finalize with its
   `stop_reason`. If it prints `qualitative_check: true`, spawn the **terminator
   subagent**; if its `round-<round_num>-terminate.json` says stop, go to Finalize with
   `stop_reason: "converged"`. Otherwise continue. You never judge a plateau yourself.
2. **Select survivors.** The pool is every candidate without `killed_generation` or
   `discarded: true`. Run
   `pareto_rank.py --candidates-dir eval-and-optimize/candidates --objective <name>:<direction> ...`.
   If the pool has one candidate, it survives and no selector runs. Otherwise spawn the
   **selector subagent** with `ranked_pool` and `max_survivors`. Validate its
   `round-<round_num>-select.json`: drop labels outside the pool; if it named labels but none
   are in the pool, keep the whole pool this round; otherwise keep the named ones that are
   in the pool. Write `killed_generation: round_num` to every pool candidate not kept (do not
   delete files or working directories).
3. **Train-evaluate survivors** (`references/roles/evaluate.md` on the train split), all at
   once.
   - Without `max_train_batch_tasks` (full-split mode): evaluate the survivors that
     lack a `train` channel; a cached `train` channel is reused.
   - With `max_train_batch_tasks` (batch mode): run
     `python eval-and-optimize/scripts/train_batch.py --train-dir <datasets.train> --size <max_train_batch_tasks> --seed <train_batch_seed> --round <round_num> --out eval-and-optimize/analysis/round-<round_num>-train-batch.json`
     and evaluate **every** survivor on exactly its `task_ids` (the `evaluate` tool's
     `tasks`), even one with a `train` channel: a result on another round's batch is not
     comparable. Record each with `state_io.py ... --channel train --replace`, then run
     `check_records.py train-batch eval-and-optimize/analysis/round-<round_num>-train-batch.json --candidates-dir eval-and-optimize/candidates --labels <survivors>`.
     Step 4 analyzes these batch results.
4. **Analyze.** First, rationales: collect the failing train tasks of every survivor (up to
   `max_trials` per survivor, the same trials the analysis must cover); for each one without
   `analysis/rationales/<task>.json`, spawn a **rationalizer subagent**, all at once, and
   run `check_records.py rationale <file> --task-dir <datasets.train>/<task>` on what it
   wrote — it also requires the reference answer. Rationales are cached per task and reused
   in later rounds. A rationalizer that cannot complete its task, or whose file still fails
   the check after two fix attempts, leaves no file: that task is analyzed without a
   rationale, and analysis continues. Then spawn one **analyzer subagent per survivor**, all
   at once, each with its label, the round, its own train results and its peers'. Every
   survivor is re-analyzed every round: its peers have changed. Merge each scratch
   `analysis/round-<round_num>-<label>.json` into `analysis/candidate-analyses.json` (keyed
   by label, atomic write, earlier rounds' entries kept) and delete the scratch files. Run
   `check_records.py analysis analysis/candidate-analyses.json --candidates-dir candidates
   --labels <all survivors> --max-trials <max_trials> --max-divergent-pairs <max_divergent_pairs>`;
   on failure send the analyzer concerned its problems. Then spawn the **round-analysis
   subagent** to write `analysis/round-<round_num>.md`.
5. **Propose.** Spawn the **proposer subagent** with the survivors, the round and this
   round's proposal cap (step 0b) as its `max_proposals`. Run `check_records.py proposal` on
   each file it wrote and
   `check_records.py proposals proposals/round-<round_num> --analyses analysis/candidate-analyses.json --labels <all survivors> --candidates-dir candidates --max-proposals <the round's cap>`.
   It refuses an ancestor that is not a survivor, two proposals with the same description and
   more proposals than the cap. Build only the proposals that pass: a proposal file that still
   fails after two fix attempts is deleted and named in the round summary, and the rest of
   the round goes on.

   **Zero proposals does not end the loop while failures remain.** Run
   `python eval-and-optimize/scripts/check_records.py unresolved analysis/candidate-analyses.json --candidates-dir candidates --labels <survivors>`.
   If it lists train failures no survivor fixes and the step-0 budget check allows another
   round, send the proposer (`followup_task`) that output and the instruction to change
   mechanism: an attempted lever that failed (for example prompt or context text) is
   evidence for a different lever (executable code, a tool, a mandatory graph stage), not for
   stopping. Only when the check reports nothing unresolved, or the budget is spent, go to
   Finalize.

   Re-propose **at most once per round**. If the second attempt also yields zero proposals,
   go to Finalize with `no_proposals` and a `progress_note` stating that the proposer found
   nothing to build.
   **Never close an empty round and continue:** nothing changes between two rounds without
   candidates, so every later round is empty too.
6. **Build candidates.** Allocate the next unused labels, then spawn one **builder subagent
   per proposal**, all at once. Each build is isolated to its own `agents/<label>/` and
   reviews through the harness's `review` tool. After each, run
   `check_records.py build --run run.json`, `implementation` and
   `candidate --builds-dir --round <round_num>` on what it wrote. A build that cannot be
   completed produces no candidate and leaves a record in
   `rejections/round-<round_num + 1>.json` — that's expected, not an error to retry
   automatically; the next proposer reads it. Check every rejection with
   `check_records.py rejection eval-and-optimize/rejections --label <label> --round <round_num + 1> --results-dir eval-and-optimize/results --max-fix-attempts <max_fix_attempts>`;
   when it fails, send the builder its output (`followup_task`): a build that reached review
   is repaired and committed, never rejected.

   A build's review never vetoes a candidate, so expect candidates whose scores turn out
   flat, worse, or even zero. That is not a build failure to suppress: ranking them is
   step 7's and the selector's job, and a non-improvement is evidence the next round's
   analysis needs.
7. **Validation-evaluate the new population.** For every survivor and newly built candidate
   missing a `validation` reward channel, follow `references/roles/evaluate.md` against the
   validation split, all at once. A new candidate whose evaluation still fails after its
   retry is recorded as failed (`state_io.py --failed`) and the round goes on; it has no
   score, so it cannot rank or win.
7b. **Score trajectories** (only with `trajectory_scorer: goal-tree`, right after the
   validation evaluation). The candidates are this round's survivors and its new candidates
   (`<labels>`, comma-separated). It never affects ranking or termination; the selector and
   the proposer may read it as context.
   1. If `analysis/round-0-goal.json` is missing, spawn the **goal-tree subagent** in mode
      `generate` with output `analysis/round-0-goal.json`, and run
      `goal_tree.py check analysis/round-0-goal.json`. If it still fails after one follow-up,
      delete the file and continue without trajectory scoring this round.
   2. Then, in every round including round 0, if `analysis/round-<round_num + 1>-goal.json`
      is missing, spawn the goal-tree subagent in mode `update` with the latest tree (highest
      `round-*-goal.json`), `analysis/round-<round_num>.md`, `round_num` and output
      `analysis/round-<round_num + 1>-goal.json`, and run
      `goal_tree.py check <output> --previous <latest tree> --round <round_num>`. A tree is
      named after the round that will read it: round 0's analysis writes
      `round-1-goal.json`. If it still fails after one follow-up, delete the output and skip
      trajectory scoring this round, as for a failed `generate`; the next round updates
      from the same latest tree.
   3. Run `python eval-and-optimize/scripts/goal_tree.py groups --eval-dir eval-and-optimize --labels <labels> --round <round_num> --max-tasks <max_trajectory_tasks>`.
      It refuses to run until step 2's tree exists. If it prints a `skip` reason, record
      nothing this round. Otherwise spawn one **trajectory-scorer subagent per group**, at
      most 8 at a time, each with its group's JSON object copied into its
      message, and run `goal_tree.py check-scores <output> --labels <the group's trace labels>`
      on each file. A group that still fails after one follow-up is skipped.
   4. Run `python eval-and-optimize/scripts/goal_tree.py record --eval-dir eval-and-optimize --labels <labels> --round <round_num> --max-tasks <max_trajectory_tasks>`.
      It writes each candidate's `validation-trajectory` channel and `trajectory_detail`,
      replacing last round's for a survivor, since survivors are re-scored every round. A
      candidate with no scored group this round gets no record and keeps its previous
      channel. Then delete `analysis/scratch/`.
8. Update `run.json`'s `progress_completed`: `round_num + 1` with `progress_unit: round`;
   with `progress_unit: candidate`, the number of candidates built so far (every candidate
   record except the baseline and discarded ones, killed ones included).

   Before that, verify the round is durably resumable: each committed candidate has
   state-helper-written rewards, every successful build consumed its proposal, every pool
   candidate not kept in step 2 has `killed_generation`, and `analysis/round-<round_num>.md`
   exists. Do not reconstruct these records retrospectively after evaluation.
9. **Write the round summary** `analysis/round-<round_num>-summary.md` (at most 30 lines) and
   end: the round number; the survivors and the candidates marked killed; each new
   candidate's label, ancestor, optimization type and validation score (train score for
   survivors where measured); the best validation score so far and its label; the stop
   decision, if step 0, 0b, 1 or 5 made one (`stop_reason` and its evidence), else "continue";
   and any problem the run driver should know (a role that failed its checks, a dropped
   proposal, a rejected build, a failed evaluation, a review whose task outputs were not
   collected, skipped trajectory scoring or a skipped group). This file is all the run driver
   keeps from your round.

## Finalize (run driver)

Finalize is reachable only from a stop the loop itself decided: `round_num` reached
`max_rounds` (`max_rounds`), `candidate_budget.py` found the candidate limit reached
(`max_candidates`), `terminate.py` said stop (`objective_reached` or `converged`; never
without a terminator),
the terminator subagent judged a qualitative plateau (`converged`), a re-proposed round was
still empty (`no_proposals`), or the step-0 budget check could not fit even a reduced round
(`budget_exhausted`). A good score is not a stop reason. Write that reason to `run.json` as
`runtime_metadata.stop_reason`, and run
`python eval-and-optimize/scripts/check_records.py finalize eval-and-optimize/run.json --candidates-dir eval-and-optimize/candidates`
before setting `status: "completed"`. If it fails, you are not done: continue the "Round
cycle" with the next round.

1. Pick the winner with
   `python eval-and-optimize/scripts/pareto_rank.py --candidates-dir eval-and-optimize/candidates --objective <name>:<direction> ... [--regression <name>:<direction> ...] --winner`
   It considers every measured candidate, killed ones included;
   regressions against the baseline dropped. On the primary Pareto front, candidates
   with equal objective scores are compared by `validation-trajectory.metrics.aggregate`
   (higher is better), then by the configured objective metrics on train using their
   maximize/minimize directions and Pareto dominance. Skip a stage if any candidate
   still tied in that group lacks its required measurements. Remaining ties and
   tradeoffs between different primary objective vectors go to the oldest candidate
   (generation, then numeric label suffix). Test scores never break ties. The unchanged
   baseline is eligible ("did anything beat doing nothing?"); if it wins, say "no improvement
   found".
2. Spawn the **report subagent** ("Final report" below) to write
   `eval-and-optimize/OPTIMIZATION.md`.
3. Update `run.json`: `status: "completed"`, `winner_agent: <label>`,
   `summary: <one-line>`, keeping `runtime_metadata.stop_reason`, then run the `finalize`
   check above once more on the written file.
4. Tell the user the winner's `agents/<label>/` path, and that the loop inputs' "finalize the
   run" command, copied exactly (it takes `run_root`, not `experiment_dir`), writes the final
   records and the audit in a host terminal. Do not
   overwrite the user's own agent source: copying the winner over it is a separate,
   deliberate step the user takes.

## Round analysis (role)

Instructions for the round-analysis subagent: read `<skill>/references/round-analysis.md`
and follow it exactly. The `validation-trajectory` channel and `trajectory_detail` are on
the candidate records when the run has a `trajectory_scorer`; leave out the Trajectory
Rewards section only when no survivor has that channel, as the format says.

## Final report (role)

Instructions for the report subagent. Use the candidate records, their `generated_from` and
rewards, `analysis/candidate-analyses.json` and the winner label. Write `OPTIMIZATION.md`
with: Summary (baseline vs best rewards, rounds completed, total agents), Reward Breakdown
table (one row per agent, per-dimension columns), Lineage Tree (ASCII, following `ancestor`,
with rewards and optimization type; every agent appears, the winner marked `* BEST`),
Round-by-Round Analysis (synthesized from the per-agent analyses by generation),
Optimization Insights. Real data only.
