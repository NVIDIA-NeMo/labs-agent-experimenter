<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Propose candidate changes

Read `../state-schema.md` first, especially "Proposal handoff" (the
payload must validate as a `CodeChange`).

## Inputs

- `analysis/candidate-analyses.json` — each survivor's structured analysis.
  Work from these directly; **do not first rewrite them into one merged
  narrative** (`round-N.md` is for the terminator and the report, not for you).
- The run's evolution tree:
  `python eval-and-optimize/scripts/evolution_tree.py --run-dir eval-and-optimize nodes`
  (every candidate, killed ones included, with its slim record, analysis and the
  `rejection_feedback` of builds that failed from it), `... lineage <label>`,
  `... children <label>`, and your survivor context
  `... proposer-context <survivor labels>` (handle, rewards, metadata,
  `architecture.md`). Use these rather than assembling the history yourself.
- Each survivor's `agents/<label>/architecture.md`, and the agent's
  `ETHOS.md` when present (authoritative purpose, interface and boundaries;
  never edit it or encode the repair in it).
- `objective_function`, `regression_metrics`, `max_proposals` (this round's cap: lower than the
  run's when its candidate limit is nearly reached).

## Ground proposals in source and evidence

Read relevant ancestor source alongside the ETHOS and architecture diagrams.
Inspect existing tools, methods, and skills before choosing the repair. Source
inspection is read-only; the builder implements the change. Read task-visible
evidence: for any repair concerning computation
over structured inputs, inspect that repair's own task documentation and
representative schema/rows before proposing it (inspection done for a different
repair doesn't count). Inspect them in a live task shell: the `task_shell_open` tool (`task`) returns a handle, `task_shell_exec` (`shell`, `command`) runs a command in it, and `task_shell_close` (`shell`) closes it when done (see `../harness.md`). Close every shell you open as soon as its inspection is done, and before you finish; the harness holds a fixed number of shells, and ones left open starve every later role. The train task directory (`datasets.train/<task>/`) holds only the instruction, verifier and task metadata; the data and documentation the agent works with exist only inside the task environment (for DABStep, `/workdir/data`). Never read validation tasks.

## Steps

1. **Hypotheses from analysis.** From each survivor's
   `failure_classification.clusters` and matching `trial_analyses`, list the
   still-observed mechanisms. Write provisional hypotheses down (cause, task
   ids, intended behavioral contract, possible graph change) *before*
   looking at history, so history refines them rather than replacing them.
2. **Audit history.** For each hypothesis, search every candidate's
   `generated_from` (description and payload, including `shared_contract`)
   across all branches and optimization types for a prior attempt, and every
   `rejections/round-*.json` entry for proposals that never produced a
   candidate. Follow `ancestor` labels to find parents, siblings and
   descendants. For a matching attempt, compare its validation/train rewards
   with its parent and read its trials and analysis: did the bug persist, get
   partly fixed, or get replaced by a different bug? A failed final answer or
   a killed node does not by itself show the repair had no effect; don't
   invent an explanation when the evidence is missing. If an attempted behavior helped on
   another branch, consider that ancestor.
3. **Revise.** The same rule may work better as a method, tool, prompt or
   mandatory graph stage — they differ in when they run and whether the
   solver uses their result. If a prior tool was never called or its output
   was bypassed, an enforced handoff is a genuinely new attempt. Rejected
   builds may refine a change but are not new root causes.
4. **Rank root causes, then fill the budget.** Order is by the number of
   distinct affected tasks (grouping causes that share one stable repair
   contract), then by the easiest reliable fix. Analysis order is
   presentation, not priority. Count the distinct unresolved, addressable
   root causes affecting an active objective:
   - at least `max_proposals` → write **exactly** `max_proposals` proposals;
   - fewer → write one per qualifying root cause;
   - preserve distinct failure mechanisms in the diagnoses. Related repairs may
     share one cohesive task-independent capability with explicit public method
     contracts, shared data loading, and supporting calculations. Multiple related
     operations need not be one function or share an identical failure mechanism.
     Name that capability in `shared_contract`, preserve its diagnoses in
     `supporting_root_causes`, and count the covered repairs once in the portfolio;
   - none → write zero and say so. "None" means `check_records.py unresolved`
     reports nothing; otherwise the loop sends you back to change mechanism.

   This is budget saturation, not survivor coverage: don't force one per
   survivor, and branch several proposals from the best-suited ancestor if
   that's where the causes are. Fill the budget whenever the evidence
   supports it.
5. **For each proposal:**
   - `ancestor`: the **survivor** most affected by that root cause, by its exact label.
   - `description` (the `Improvement.optimization`): the cohesive capability or
     behavior change and its integration. Include source-grounded file paths,
     callable contracts, and implementation details useful to the builder.
   - `payload.root_cause`: a pure diagnosis completing "The agent
     underperforms because …" — no remedy in it. If you cannot state the failure cause
     independently of the fix, drop the hypothesis.
   - `payload.supporting_root_causes`: the source diagnoses, preferably
     verbatim. Combine causes into one proposal only when the evidence
     establishes one stable, task-independent contract that owns all of them
     — then set `payload.shared_contract` to that contract, and don't spend
     another slot restating it. Otherwise `shared_contract` is `null`. A
     shared domain, symptom or possible remediation is not a shared cause.
   - `payload.optimization_type`: chosen through the lever cards. Read `../levers/index.md`
     (the Optimization Lever Index and its routing tree), pick the lever from the nearest
     evidence-backed root cause, read that lever's card (`../levers/<lever>.md`), and choose
     one of its subtypes. `add_tool` may introduce a cohesive collection of tools, with
     contracts and registration for every public operation; the singular subtype name
     does not mean one callable. For executable work the deciding question is who chooses the call:
     Python at a fixed point → `topology`; the LLM when relevant → `tools`. A documented
     formula, filter or aggregation is code, never `context` or `prompts`. If no branch fits
     cleanly, propose nothing for that cause. Required.
   - `payload.expected_architecture`: the complete Mermaid flowchart expected
     after the change, starting with `flowchart` (no Markdown fences). Start
     from the ancestor's diagram, keep its nodes and edges, draw the new node
     with its exact input/output edges. If a new stage is mandatory, remove
     any edge that lets its consumer bypass it.
   - `payload.task_ids`: 1-3 train tasks the ancestor actually fails or
     barely passes *because of this root cause*. They must be exactly the
     `TrialResult.task_id` values the evaluate role (`evaluate.md`) records (the
     Harbor task directory's basename). Don't pad with unrelated passing tasks.
   - `payload.evidence`: one entry per task in `task_ids`,
     `{"task_id", "inspected": [files, rows or traces you actually read],
     "finding": "<what they showed about this cause>"}`. Fill it from the
     task-visible inspection required above (documentation and, for any
     structured-data repair, representative schema and rows of that task).
     It is how the run proves the inspection happened; the checker rejects a
     proposal without it. Do not list a file you did not read.
6. **Rules every proposal must meet:**
   - A cohesive diagnosed behavior; the chosen type names its primary lever.
     Supporting methods, modules, tests, wiring, and aligned agent-facing text
     belong to the capability. Don't bundle unrelated fixes.
   - A concrete, evidence-based path to improving an objective metric;
     regression metrics are guardrails, not targets.
   - Generalizes: no hardcoded task ids, example values, keywords or expected
     answers. Visible tasks are evidence, not the full specification.
   - Never propose exceptions, non-zero exits or withheld answers as normal
     agent behavior; the agent must return its best available result.
   - Focused does not mean a quick patch. Propose a complete, production-level agent change
     with a clear contract, reliable wiring, typed inputs and outputs where appropriate, and
     useful behavior under recoverable failures.
   - Branch from any survivor — usually the top scorer, but a lower-scoring ancestor is the
     right base when it uniquely passes tasks the top scorer fails.
   - Choose repair boundaries from the evidence. Complete reusable capabilities
     may cover related failures; a narrower symptom patch is not a prerequisite.
     Prefer semantic inputs and complete calculations over leaving repeated data
     preparation and intermediate calculations to the model.
   - If recent generations have stopped improving the objective, broaden the
     hypotheses you consider — still grounded in an unresolved analyzed cause.
     Compare which levers earlier attempts used, from their `generated_from.payload`
     (`optimization_type`, `description`, `shared_contract`, `expected_architecture`), never
     from their source: if they were all prompt or context changes, the unexplored lever is
     executable code — a deterministic matcher, calculator or tool whose output the solver
     must use. "No distinct proposal remains" is almost never true while train failures
     persist; `check_records.py unresolved` decides, not your sense of exhaustion.
7. Before writing, audit each final proposal against the historical
   contracts and task ids once more; keep only those with a concrete reason
   to beat the prior attempt or that address a distinct unresolved cause.
8. Write each as `proposals/round-<round_num>/proposal-<new-label>.json`
   (`new-label` is the next unused `agent-N`, allocated sequentially across
   the whole run, not per round), in priority order. Run
   `python eval-and-optimize/scripts/check_records.py proposal <file>` on each
   and fix every problem it reports, then check the round as a whole (every `ancestor` a
   survivor, no two proposals with the same description, at most `max_proposals`):
   `python eval-and-optimize/scripts/check_records.py proposals proposals/round-<round_num> --analyses analysis/candidate-analyses.json --labels <survivors> --candidates-dir candidates --max-proposals <max_proposals>`.
   `<survivors>` is every candidate without `killed_generation`, not only the
   newest; the checker rejects a list that leaves one out.
9. Do not write anything to `candidates/` here — that only happens once a
   build commits. Do not delete the scratch files; the build step consumes
   them.
