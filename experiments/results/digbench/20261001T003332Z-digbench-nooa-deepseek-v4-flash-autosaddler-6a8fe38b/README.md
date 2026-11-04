<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DiG-bench AutoSaddler: final result

This completed result replaces the C11 in-progress checkpoint published in
MR !240. It is the continuation of the same optimization, not an independent
run. The existing Experimenter result is unchanged. Overview promotion and
the per-run-baseline comparison are retained.

| Normalized progress | Baseline | Final winner C17 |
| --- | ---: | ---: |
| Initial in-loop validation | 3.3333% | 7.7976% |
| Final test, all six tasks | 7.9167% | 10.2976% |

The final test improvement is **2.3810 percentage points**. Both final test
evaluations contain all six expected trials and zero harness errors. These
are single evaluations, not repeated measurements or confidence intervals.
The earlier checkpoint tested C11, not C17, and used a different baseline
evaluation containing one failed trial. Its test scores (6.1310% baseline,
5.8333% C11) should not be mixed with the final evaluation.

AutoSaddler completed 22 rounds and exported 16 candidates. C17 is exported as
`agent-13`, the recorded final winner, with commit
`a1132f11b91899c51301befe40f2878683d61191`. Candidate labels and exported agent
indices are different numbering schemes.

## Provenance

- Source run: `/mnt/nvme1/sklingler/digbench-nooa-deepseek-v4-flash-autosaddler/20260930T164931Z`.
- Optimization identity: `075bb51c-16bc-4dd4-b192-ea5c1913d659`, iteration 1.
- Final baseline: `iterations/iteration-0001/baseline/summary.json`.
- Final winner: `iterations/iteration-0001/winner/summary.json`.
- Baseline holdout finished 2026-10-03 15:35:33 UTC; winner holdout finished
  2026-10-03 16:13:24 UTC.
- Baseline source: `a2d72089fb2b0ac0601d673647dcb0fde5c83de5`.
- Registry: `e8977ec00477c510dedc35a6c928382cef99859f`.
- Experimenter source: `912881739f1041a810c80999b984d4932238ab72`.
- AUT: DeepSeek V4 Flash, pinned NOOA 0.0.9; optimizer Codex uses Terra.
- Agent budget: 30 minutes plus 120-second cleanup grace; unchanged.

The published scores and identity are the output of the standard durable-result
recorder, using the completed native exports and final holdout summaries:

```bash
uv run python experiments/experiment_results.py record \
  /mnt/nvme1/sklingler/digbench-nooa-deepseek-v4-flash-autosaddler/20260930T164931Z \
  --skip-trace-analysis
```

Source summary/configuration hashes and the canonical exported-optimization
digest are retained. Missing fields remain missing: the recorder does not emit
a run completion timestamp or individual test-task rows for these summaries.
The job completion times above come from the native Harbor job results.
No raw traces, reasoning, credentials, agent changes or infrastructure changes
are committed. This publication neither restarts nor modifies the experiment.

The usage backfill adds 532 recorded optimization entries (including 61 optimizer
phase records) and six fresh baseline-test entries to the six existing winner-test
entries. Both held-out tests are excluded from optimization budgets. It checks the published
native run UUID and every pinned source hash before extraction. Existing token
counts and all published scores and selection remain unchanged. The ledger is
partial accounting; shared baseline references are excluded and verifier
completeness is unknown. See the extraction instructions in
[`experiments/README.md`](../../../README.md#backfilled-published-controls-and-autosaddler-runs).
