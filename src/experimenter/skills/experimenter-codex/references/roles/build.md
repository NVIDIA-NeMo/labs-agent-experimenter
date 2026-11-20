<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Build a candidate

Read `../state-schema.md` first, especially "Proposal handoff."

## Inputs

- `proposal_path`: `proposals/round-N/proposal-<new-label>.json`.
- The agent's `ETHOS.md` when present — authoritative design context for the
  domain boundary, not evaluation evidence. Don't invent requirements the
  traces don't demonstrate.
- The agent under test's credentials and network allowlist are the harness's: a
  review pass runs the candidate with exactly the settings its later evaluation
  uses, and you never see them.
- Budgets (`builder_config` in the run config, given in the loop inputs):
  - `max_fix_attempts` repair passes (2 by default). Each review pass may make **at most
    one** repair; a pass that repairs is followed by a fresh pass. After the repair budget
    is spent there is one final **read-only** pass.
  - `max_primary_change_units` (null by default: no numeric size limit; see step 3).

  Nothing enforces these for you — count your own passes and stop at the
  limit.

## Steps

1. **Fork.** Copy `agents/<ancestor>/` to `agents/<new-label>/` verbatim, excluding at any
   depth `eval-and-optimize`, `artifacts`, `dataset`, `scratch`, `.git`, `.runtime-cache`,
   `.claude`, `.uv`, `.venv`, `__pycache__` and every name matching `*traces*` or
   `*eval-and-optimize_*`, and the ancestor's top-level `architecture.md` (it describes the
   ancestor; step 7 brings it back). Never touch the ancestor's directory. Confirm
   `main.py`, `pyproject.toml` and `uv.lock` are present
   (`runtime_layout.REQUIRED_CANDIDATE_FILES`).
2. **Gather evidence before the first edit.** Read the proposal (its
   `description`, `root_cause`, `supporting_root_causes`, `shared_contract`,
   `expected_architecture`, `optimization_type`) and
   the ETHOS, and **the lever card for the proposal's `optimization_type`**
   (`../levers/index.md` maps every type to its card; read e.g.
   `../levers/tools.md` for `add_tool`). The card
   lists the approved approaches, positive and negative examples, what not to
   do, and the evidence of success your review passes must look for. For
   `models_and_configs`, use only models in `../levers/models.yaml`.
   Then, for each task in `task_ids`, read its instruction, its
   rationale `analysis/rationales/<task>.json` when present (the public steps a
   correct agent takes), **and** the task-visible documentation, relevant schemas
   and representative data needed to understand the diagnosed behavior — the
   instruction alone is not sufficient evidence. Inspect
   them in a live task shell backed by your candidate: the `task_shell_open` tool (`task`, `candidate`: `<new-label>`) returns a handle, `task_shell_exec` (`shell`, `command`) runs a command in it, and `task_shell_close` (`shell`) closes it when done (see `../harness.md`). Reuse one shell for the complete inspection of a task, and open a replacement only when the next check deliberately needs an untouched environment. Close every shell you open as soon as its inspection is done, and before you finish; the harness holds a fixed number of shells, and ones left open starve every later role. The train task directory (`datasets.train/<task>/`) holds only the instruction, verifier and task metadata; the data and documentation the agent works with exist only inside the task environment (for DABStep, `/workdir/data`). List the files, rows and commands you actually inspected in
   `evidence`. Never read validation tasks.

   Before the first edit, start the build record
   `eval-and-optimize/builds/<new-label>.json`:
   `{"label", "optimization_type", "max_fix_attempts", "target_task_ids", "evidence": [{"task_id",
   "inspected": [...], "finding"}], "contract_coverage": [], "primary_change_units":
   null, "review_passes": []}` with one evidence entry per target task. Editing before this record exists means
   the evidence step was skipped.
3. **Implement the cohesive capability.** Choose clear module and class boundaries.
   Supporting methods, shared data loading, caching, tests, wiring, and aligned
   agent-facing text belong to the capability. When `max_primary_change_units`
   is set, count cohesive capabilities, not functions or files.
   An `add_tool` change may add a collection of tools with shared state
   and helpers; register each intended operation independently so the model can
   choose among them. The subtype name is not a limit on the number of callables.
   Exclude unrelated fixes and speculative features. Prefer semantic inputs and complete reusable
   calculations over requiring the model to reconstruct intermediate steps.
   Add focused behavioral tests under `candidate_tests/test_*.py`, using synthetic
   fixtures and boundary cases; never read or modify protected benchmark verifier
   tests. Format changed Python files with Ruff, require E4/E7/E9/F lint checks,
   and run the candidate tests with pytest in the locked uv environment. A definite
   formatting, lint, or unit-test failure blocks promotion; repair it within the
   build budget or reject the candidate.
   - When `shared_contract` is set, implement that complete contract and
     exercise every mechanism in `supporting_root_causes` — no broader.
   - When stable documented rules can be expressed deterministically, encode
     them in the method or tool itself rather than moving them into a prompt.
   - **The optimization type fixes the lever.** `add_concrete_method`,
     `edit_concrete_method`, `add_tool`, `edit_tool` and `make_method_concrete` mean
     executable logic: code that reads data, filters, matches rules or computes, and whose
     result the solver uses. A method whose body only stores, returns or appends instruction
     text is a prompt change, whatever its name. The full DABStep run built every "concrete
     method" as a context-injection of instructions, so every round re-tested the same lever
     and the loop stalled. Proposals are graph-level by design and never spell out the
     executable rule: find it in the target tasks' documentation, schemas and data you
     inspected in step 2, and encode it. "The proposal does not specify an executable
     condition" or "it would be hard to generalize" is never a reason to reject; open
     iteration 6 rejected all three round-0 builds that way and ended with no candidate.
   - **Code implements the documented contract, not the target's shape.** Before writing a
     tool or concrete method, list every input dimension the documented rule defines (from
     the task documentation and data schema, not from the target question). The code must
     either handle each dimension or explicitly refuse inputs it does not cover — returning
     a clear "not handled" result the solver falls back from — never silently ignore one:
     code must not fit the visible tasks. Record this as `contract_coverage` in the build
     record (`{dimension, status: handled|rejected, note}`). In the DABStep skill-loop smoke
     run a fee matcher filtered only the two dimensions its train target used, its docstring
     sent every fee question to it, and validation dropped from 0.67 to 0.
   - No benchmark knowledge in code or prompts: no keyword triggers, lookup
     tables, branches on task-specific strings or ids, observed inputs or
     expected answers. Small representative *examples* in skills, prompts and
     injected context are encouraged when they illustrate a general rule.
   - Don't introduce exceptions, non-zero exits or withheld answers as a way
     to reject uncertain plans or low-confidence results; the agent must
     return its best available result. Reserve failures for genuinely
     unrecoverable runtime or infrastructure conditions.
   - **Wire it up**: confirm the new unit is actually reached on the agent's
     real execution path (dispatch tables, registries, imports). An unreached
     handler is a silent no-op. Before the first review, verify integration in a task shell
     opened with `candidate: <new-label>` (a copy of your candidate as it is when the shell
     opens, so open a fresh one after an edit): run the full entrypoint on a target task
     with `task_shell_exec`'s `timeout_sec` set to 1800 — never a shorter timeout for a full
     agent run — and check in the trace that the new code is actually called.
   Make durable edits only in `agents/<new-label>/`.
4. **The review task set** is chosen by the harness, not by you; `review` prints it with every
   result. It stays **fixed across every pass** so results remain comparable:
   - **Targets**: the proposal's `task_ids` that exist in the train dataset.
   - If none survive that filter, the **first two** train tasks in listed
     order, and nothing else.
   - **Regression controls**: otherwise up to **two** non-target train tasks
     whose trial in `candidates/<ancestor>.json`'s `train` channel has
     `status: "completed"` and `error: null` — runtime health, not
     correctness. No ancestor `train` channel → no controls.
5. **Review pass.** Run the candidate's **full entrypoint** on every task in
   the set, each in a fresh task environment built from the candidate as it
   is *now*, in candidate-backed task shells; a review never starts an
   evaluation.
   - After the pass's repair, call the harness's `review` tool with `candidate`
     (`<new-label>`) and `pass_number` (`<k>`). A tool call that fails to start is never a
     reason to reject the build. The **harness** picks the fixed set (step 4) and runs the
     pass: it opens a fresh candidate-backed task shell per task, runs the entrypoint in all
     of them concurrently, records each task's `outputs` (the files the run wrote, wherever
     the task's contract puts them), the `answer` they make, `agent_log_tail` and
     `trace_listing` (from `trace_spans.py`) in
     `eval-and-optimize/results/build-<new-label>-pass-<k>.json`, retries a failed task once
     and closes every shell. The tool blocks until that file exists and returns each task's
     answer. A pass takes several minutes, because the candidate runs every task: if it
     returns `"waited": "timeout"`, call `review` again with the same arguments. Never
     record a pass before that; a builder that did called the harness silent a minute before
     its complete result arrived. Copy each task's `answer` into the pass's `tasks` entry;
     the commit check compares them. Never write or edit that file yourself: the commit
     check accepts only files the harness produced, and the run's review audit compares
     every recorded pass with the passes the harness actually ran. A task with an `error`
     after the retry is `inconclusive`; every other task is judged from what the file shows.
     A pass can take up to about 30 minutes per task; a review that has not returned is
     still running, never "stalled", and never a reason to reject the build. Never call
     `task_shell_close` with `all` yourself: it belongs to the round runner, between phases.

   **Actually execute the candidate; never generate its output yourself.** Don't shorten its
   task timeout. A review pass has no verifier score: judge each answer from the task
   evidence you gathered in step 2 and the rationale's final answer. **Never write a reward
   channel from a review pass.**

   **A verdict needs the answer you read.** `output_ok`, `unit_executed` and
   `result_used` record what the pass file shows for that task (its `answer`
   and `trace_listing`), never what the code should produce. A round-12 build
   claimed the expected answer it never saw, and its code computed a
   different one.

   For **every** task inspect separately:
   1. the final output or answer artifact — present, in the requested schema,
      supported by the task evidence. When a wrong answer carries the right
      values, compare its exact rendering with the final answer in the task's
      rationale (`analysis/rationales/<task>.json`) — separators and spacing,
      order, precision, units. Verifiers parse strings: DABStep's scorer reads
      `286,381,…` without spaces as one comma-grouped number and fails it, while
      `286, 381, …` matches in any order. A rendering difference is a concrete,
      in-scope defect, not an inconclusive pass;
   2. the complete trajectory (the pass file's `trace_listing`) — ignored
      instructions, failed or repeated calls, validation errors, empty model
      responses, and whether the changed unit actually influenced the answer.

   Tool-call counts, exit status or the mere presence of the new code are not
   enough. For **targets**, establish that the change is wired into the
   execution path and addresses `root_cause`. For **controls**, look only for
   a *new* runtime failure or task-contract violation plausibly caused by
   this change — don't repair an unrelated failure or chase reward. Before
   deciding, read the diff against the ancestor and count its primary units;
   if it exceeds the budget, use this pass's repair to shrink it.

   Classify what you find: a non-zero exit the candidate itself introduced is
   a **defect**; a bridge, sandbox, Docker or other infrastructure failure is
   **inconclusive**, never evidence for a candidate edit.
6. **Repair, at most once per pass.** If the pass found a concrete, in-scope
   defect and repair budget remains, make the one minimal repair and go back
   to step 5 for a fresh pass on the same task set. If no repair is needed,
   the candidate is ready. The pass that follows your last allowed repair
   **is** the final read-only pass: make no edit after it and stop. A build
   therefore runs at most `max_fix_attempts + 1` passes; do not run another
   pass to "confirm" an unchanged candidate — it spends task-shell time and
   only measures noise. The `build` check rejects a defect pass that has
   repair budget left but records no repair, or a repair with no pass after
   it.

   **A target that still fails the way the analysis diagnosed is an in-scope
   defect.** If its trajectory shows the same wrong field, predicate,
   calculation or skipped step the proposal set out to fix, the change does
   not yet address `root_cause`: while repair budget remains you must repair,
   not commit. Reading the trajectory decides this, not the score — a target
   can fail for an unrelated reason (that is not this build's defect), and
   a passing score can hide that the new unit was never used.

   After every pass, append to the build record's `review_passes`:
   `{"pass": <n>, "task_ids": [...the fixed set...], "verdict": "ready" |
   "defect" | "inconclusive", "observation": "<summary>", "repair": "<the one
   repair made>" | null, "repair_kind": "wiring" | "logic" | "prompt"  /* with
   a repair */, "tasks": [{"task_id", "answer": "<copied from the harness result>", "output_ok": true|false,
   "trajectory_finding": "<what the trajectory showed>",
   "addresses_root_cause": true|false, "unit_executed": true|false,
   "result_used": true|false  /* targets only */}]}` — one `tasks` entry per
   task in the pass, written from its output and trajectory. A pass may only
   be `ready` if every target has `addresses_root_cause`, `unit_executed` and
   `result_used` all true; the checker enforces this.

   **A bypassed unit needs wiring, not more words.** These are the review
   questions — is the change "wired into the execution path", and did "the
   changed unit actually influence the answer" — as two separate facts:
   - `unit_executed`: the trace shows the changed unit running (for a method,
     its `method.<name>` span in `trace_spans.py`).
   - `result_used`: the final answer derives from the unit's result. If the
     unit ran but the solver computed the answer its own way, this is false.
   When either is false for any target, more instructions will be ignored the
   same way, so the repair must be `wiring`: code that computes the answer
   from the unit's result, or checks the solver's answer against it and
   corrects it. Handing the result to the LLM as context — "mandatory
   instruction", "contract in the solving context", "output gate" in the
   prompt — is a `prompt` repair, whatever it is called. A proposal that
   promises a "mandatory" stage is only mandatory once code enforces it. The
   checker rejects any other `repair_kind` after a bypass.

   **Review does not veto — but only after the repair budget is spent.**
   When the final read-only pass is still inconclusive or still shows a
   defect, record that and **commit anyway**; full validation and selection
   decide acceptance. "Commit anyway" never means "skip the repairs". Never reject a
   candidate because its reward is flat, zero or worse than its ancestor's.
7. **Describe**, once the source is final (after the last repair). Copy the ancestor's
   `agents/<ancestor>/architecture.md` to `agents/<new-label>/architecture.md` if it exists
   and yours does not, then follow `../architecture.md` with `workdir` =
   `agents/<new-label>` and the loop inputs' `source_path` and `entrypoint` (when they are
   `none`, infer them from the ETHOS or the directory structure). Edit the copied file **in
   place** with only the minimal delta the final source differs by (nodes, edges, affected
   types, changed prompts verbatim), keeping the ancestor's sections, Mermaid dialect and
   wording. The proposal's `expected_architecture` is the intended graph.
8. **Commit.**
   - Mint `id = sha256(f"{run_id}:{new-label}").hexdigest()[:16]`. Opaque
     persistence value only — never derive lineage, paths or comparisons from
     it. `(run_id, label)` is identity; `ancestor` holds the parent's *label*.
   - Embed the scratch proposal verbatim as `generated_from`.
   - Set `description` and `ancestor` by **copying** `generated_from.description`
     and `generated_from.ancestor` exactly. They are derived copies, not your
     summary of the build: a record whose copies differ is invalid, and the
     control then cannot score that candidate at all. Put
     what you changed and why in `architecture.md`, not here.
   - Write `candidates/<new-label>.json` per the shared schema (`ancestor`,
     `generation = N + 1` where `N` is the round in the proposal's path
     `proposals/round-N/`, `rewards: {}`). Generation is the **round that
     built it**, not ancestor depth: a round-2 build from `agent-0` is
     generation 3. The terminator's
     cutoff arithmetic and the winner's oldest-first tiebreak depend on this.
   - Run `python eval-and-optimize/scripts/check_records.py implementation agents/<new-label> agents/<ancestor> --optimization-type <type>`;
     it fails when a code-level type changed only prompt-text functions.
     A failure is a defect: fix the implementation within the repair budget,
     as for any review finding. If it still fails when the budget is spent,
     commit anyway and say so in the build record. Review never vetoes;
     full evaluation decides.
   - Set the build record's `primary_change_units` from the final diff and
     run `python eval-and-optimize/scripts/check_records.py build builds/<new-label>.json --run run.json`
     (the record's `max_fix_attempts` must be the run's; the harness refuses review passes beyond it)
     and `... architecture agents/<new-label>/architecture.md`.
   - Run `python eval-and-optimize/scripts/check_records.py candidate candidates/<new-label>.json --builds-dir builds --round N`
     and fix everything it reports. It fails if the build record has no
     review pass yet: the candidate record is the **last** thing a build
     writes, after every review pass and repair. Writing it earlier makes
     an interrupted run resume an unreviewed build as if it were finished.
   - Delete `proposals/round-N/proposal-<new-label>.json`.
9. **Reject only an uncompletable build.** If the build cannot be completed
   at all — the ancestor's artifact is gone, the change cannot be applied,
   required candidate files are missing — commit no candidate. Every other
   build is committed. A rule that is hard to code, a proposal you judge underspecified,
   or a failed `implementation` check is a defect to repair, never a
   rejection. A candidate
   that runs but crashes is *not* this case: it is committed per step 6 and
   scores accordingly in full evaluation. Instead append a
   `BuildRejection` (`generation` = `N + 1` as in step 8, `description`,
   `error_type`, `reason` with the specific diagnosis, `ancestor`) to
   `rejections/round-<N + 1>.json`
   (re-read just before writing; parallel builds share the file), delete the
   scratch proposal, and report it. The next Proposer round reads it.

## Static checking is not a gate

Builds **do not gate on pyright** or any static checker. Running one is still
useful diagnostically while repairing; if you do, compare **error locations against the
ancestor's**, never raw totals — two venvs produce different stub noise with
no code change at all.
