<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Terminate? (per-round check)

Read `../state-schema.md` first.

**Who does what.** Only the qualitative plateau judgment (check 4) is a
model call. The loop runs checks 1 and 3 with `scripts/terminate.py` (given the round with
`--round`), and enforces check 2 itself. It spawns you, the **terminator subagent**, only when that script prints
`qualitative_check: true`. Then judge `analysis/round-<N-1>.md` by check 4 and write
`analysis/round-<N>-terminate.json` as `{"stop": bool, "evidence": "<the specific text
that shows stagnation, or why there is none>"}`. The rules below document what the
script computes; do not recompute them by hand.

## Order of checks — stop at the first that fires

1. **Objective reached (deterministic).** If any live candidate, or the
   generation-0 baseline even when killed, meets every `objective_function`
   metric's `target` (when set), stop. Report which
   candidate and which round. Discarded candidates never count.
2. **Round budget.** If `round_num >= max_rounds`, stop regardless of the
   checks below — this is a hard cap, not a suggestion.
3. **Pareto-front stagnation (deterministic) — this one stops on its own.**
   If the round (rounds completed so far, `round_num`) is below
   `min_rounds_before_stopping`, **continue** without checks 3 and 4: the run is too young
   to judge. With `min_rounds_before_stopping` 0 this gate never holds. Otherwise, using
   the same ranking script the select role (`select.md`) uses, compare the current Pareto
   front against the front as of the cutoff round:
   - The population is the whole history, killed candidates included. Consider only
     candidates with a non-empty `validation` metrics dict: an unscored candidate has an
     empty metrics dict, and counting it would skew both the round cutoff and the front.
   - Collect the distinct `generation` values among those, sorted. If there
     are fewer than `min_rounds_before_stopping` of them, **continue**.
   - `cutoff_round` is the `min_rounds_before_stopping`-th generation from
     the end (with 0, the earliest generation). `old` is every such candidate with
     `generation <= cutoff_round`. If `old` is empty, **continue**.
   - Now keep only the candidates scored on every objective dimension, in both the full
     population and `old`; if either is then empty, **continue**.
   - Compute the front over `old` and the front over the full scored
     population, both keyed by **label** (not `id`).
   - **If the full front is a subset of the old front, stop.** No candidate
     has newly reached the front since the cutoff; that is a deterministic
     convergence stop, and the qualitative check below is *not* consulted.
4. **Qualitative plateau (judgment) — only when the front DID move.** If the
   full front is *not* a subset of the old front, the numbers say progress,
   but progress can be cosmetic. Ask whether the loop has qualitatively
   plateaued anyway, from the latest round's `analysis/round-N.md`:

   Return **stop** only when you can cite specific evidence in the
   analysis, such as:
   - the same root cause flagged across multiple rounds,
   - survivors converging on architecturally identical mutations,
   - diagnostics getting shorter / less specific (diminishing returns),
   - every new mutation reshuffling the same component.

   Return **continue** when:
   - there's no specific textual evidence of stagnation,
   - the analysis is short, missing, or describes ongoing improvement,
   - you'd have to assume anything not actually present in the analysis.

   When in doubt, **continue** — stopping early forfeits the remaining round
   budget, and continuing costs one more round, not correctness.

   If there is no prior analysis at all (round 0), **continue** without
   evaluating checks 3 or 4.

> **Order matters, and it is not the intuitive one.** A stagnant front stops
> deterministically; a *moving* front is what triggers the judgment call.
> An earlier draft had these reversed — treating stagnation as merely a
> signal to be confirmed qualitatively — which both delays a convergence
> stop and never asks the qualitative question in the case it is meant for.

## Output

`terminate.py` prints `{"stop", "reason", "stop_reason", "qualitative_check"}`; the
terminator subagent writes `analysis/round-<N>-terminate.json`. The loop records the
decision in `run.json`'s `progress_note`.
