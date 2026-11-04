<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Select survivors / winner

Read `../state-schema.md` first.

## Deterministic ranking — script, not judgment

Pareto dominance across `objective_function` metrics (and non-regression
against `regression_metrics`) is arithmetic. **Do not eyeball it** — a
candidate population beyond 2-3 members with more than one objective is easy
to rank wrong by inspection, and getting this wrong silently drifts the
loop's behavior from the Pareto ranking the loop guarantees.

Copy the bundled `<skill>/scripts/pareto_rank.py` into
`eval-and-optimize/scripts/pareto_rank.py` during setup and use it for every
selection. It is pure arithmetic, contains no LLM calls, and takes the current
`candidates/*.json` plus objective directions. Do not write a different
ranking implementation per session. For example:

```bash
python eval-and-optimize/scripts/pareto_rank.py \
  --candidates-dir eval-and-optimize/candidates \
  --objective reward:maximize --objective shape_ok:maximize
```

It prints:

- `pareto_front`: the candidates no other candidate strictly dominates on every
  objective,
- `ranked_pool`: the live candidates sorted by front (front 0 first),
- `missing_objectives`: for each candidate, which objective(s) it's missing a score for
  (excluded from the front, not silently treated as zero).

Regression metrics never sway the ranking; they only disqualify at the winner pick.

Run it, then use its output — don't recompute the math yourself in your head.

## Survivor selection (per round) — the selector subagent's role

You are the survivor selector. The loop gives you `ranked_pool` from `pareto_rank.py` (front
0 first, then front 1, ...), `max_survivors` and the round. Write
`analysis/round-<N>-select.json` as `{"survivors": ["agent-…", ...], "reasoning":
"<brief>"}`, preferred first, at most `max_survivors`, every label from `ranked_pool`. The
loop validates it and writes `killed_generation`; you do not edit candidate records.

1. `ranked_pool` is the round's eligible selection pool, already Pareto-sorted: front 0
   (non-dominated) first, then front 1, and so on. Inside a front, candidates are
   incomparable, so prefer agents with distinct architecture changes, complementary task
   coverage and different trajectory strengths.
2. The run's history is context only, never a source of a candidate outside the pool.
   Explore it before choosing:
   `python eval-and-optimize/scripts/evolution_tree.py --run-dir eval-and-optimize nodes`
   (and `lineage <label>`, `children <label>`). For each ranked candidate, inspect its
   full node by label, including `generated_from`, reward channels and train trials, and
   its analysis when present. Compare its lineage with its siblings (`children` of its
   parent) to identify repeated failed attempts and distinct failure coverage. The ranking
   determines Pareto priority; the history supplies context for decisions within a front.
3. Do not reserve a survivor slot for a candidate merely because it was created in the
   newest generation. A new candidate that sits on a worse front and adds no useful
   architectural or failure-coverage diversity may be dropped immediately.
4. To avoid getting stuck on equivalent agents round after round:
   - prefer candidates with different `optimization_type` values, or that address
     different root causes;
   - prefer a mix of recent and older lineages over all survivors from one branch;
   - prefer an agent whose failures differ from the others already chosen;
   - read each candidate's `description` and `generated_from` to tell what actually
     changed; two agents with near-identical changes are one choice.
5. Return exactly the candidates you choose, in preference order, at most
   `max_survivors`, and state your reasoning briefly; it becomes part of the round's
   record.
6. The loop, not you, writes `killed_generation: <round>` into every pool
   candidate you did not select; files and `agents/` directories stay as
   resumable history.

## Winner selection (loop end)

`pareto_rank.py --winner` computes this deterministically; the loop runs it, no
subagent judges it. The rule it implements, from `ParetoDiversitySelector.winner`:

1. Consider **every measured candidate** — every one with a value for each
   objective in its `validation` channel — including the baseline and every
   killed candidate. "Did anything ever beat doing nothing" is exactly the
   question a killed-but-recorded candidate can answer.
2. The regression reference is the **baseline** (`generation == 0`); if it was
   never measured, the earliest-created measured candidate.
3. Keep the candidates that don't regress the reference on any
   `regression_metrics`. **If none remain, fall back to all measured
   candidates** rather than reporting no winner.
4. Run the ranking script over that set, take the Pareto front, and pick the
   **oldest** (lowest `generation`, then lowest numeric label suffix, so `agent-2` before
   `agent-10`) — prefer the simplest change that reached the front.
5. If nothing is measured at all, there is no winner; say so.
6. If the baseline wins, report it plainly as "no improvement found," not as
   a disguised success.
