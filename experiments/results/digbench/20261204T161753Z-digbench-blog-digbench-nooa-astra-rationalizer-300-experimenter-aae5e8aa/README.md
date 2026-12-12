<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DiG-bench: Experimenter with Astra Rationalizer, 300 iterations

Preliminary single-run result. The validation-selected winner is `agent-3`.
The run improves validation progress but does not improve heldout progress.

| Metric | Reused baseline | Winner |
| --- | ---: | ---: |
| Validation mean progress | 14.40% | 22.80% |
| Heldout mean per-game progress | 36.31% | 32.52% |
| Heldout levels solved | 59/171 | 58/171 |
| Fully solved heldout trials | 1/18 | 0/18 |
| Final heldout execution errors | 0/18 | 0/18 |

Heldout progress changes by **-3.79 percentage points**. Levels solved is a
separate, weighted measure; the dashboard result uses mean progress.

| Heldout game | Baseline mean progress | Winner mean progress |
| --- | ---: | ---: |
| P3 | 54.17% | 29.17% |
| P6 | 37.50% | 41.67% |
| P9 | 47.62% | 38.10% |
| P12 | 28.57% | 59.52% |
| P15 | 40.00% | 26.67% |
| P18 | 10.00% | 0.00% |

## Setup and comparison limits

- Agent under test: NOOA using DeepSeek V4 Flash with high reasoning effort.
  Experimenter uses Terra for improvement and Astra for reference solving;
  the Astra solving budget is 300 iterations, with 30 for built-in verification.
- Nine training, six validation and six heldout games. Candidate evaluations use
  one attempt per task; the reused baseline and winner heldout evaluations use
  three. Candidate concurrency is nine; heldout concurrency is six.
- Native completion accounts for 30 retained candidates excluding the seed.
  Standard resume discarded candidates 13–15 after interruption. Their original
  records remain in the published history: 34 records including the seed, three
  discarded records and 30 retained candidates. Discarded candidates consumed work
  before resumption but do not count toward native completion.
- The recovered Terra baseline is reused, including all heldout observations.
  One restored training-state score means baseline training progress is 21.95%,
  while the historical Terra optimizer saw 20.10%. Historical optimization inputs
  therefore differ; these studies are not a controlled Rationalizer comparison.
- Astra accepted references for all nine training tasks after 57 completed solve
  attempts. Full coverage was reached only in the final candidate round.
  Acceptance uses built-in verification, without an independent golden replay.
- Auxiliary trajectory feedback encountered context-limit failures. In the final
  scoring pass, 32 of 66 groups were skipped; native aggregation completed and
  recorded outcome scores were unchanged. Original candidate failures remain
  recorded, including context, guard, timeout and resource failures.

## Verification and reliability

All 18 final heldout executions completed normally. Every final saved score
matches an independent invocation of the unchanged frozen verifier CLI. Their
1,665 recorded DeepSeek V4 Flash/high calls contain zero API errors. All 37
recorded code errors were followed by further successful operations within
successful generations; no service or storage error markers were found there.

Harbor used six original-policy physical retries: four text-only guard failures,
one 7,200-second local CPU timeout and one earlier RuntimeError. The five retained
failed prefixes contain 540 successful model calls and zero API errors. A private
observer directory bug missed the first RuntimeError's original trace before
native retry overwrote it; its cause remains unresolved. The observer was fixed.
These physical retries are not extra logical attempts in the reported average.

An OpenShell provider cleanup failure occurred after native optimization had
completed. Standard resume recovered the completed winner and started heldout
without repeating the search. No operator changes to agent code, experimental
settings, score records or retry limits were made during recovery.

The export preserves all 369 candidate/task progress values and statuses, all
36 baseline/winner heldout observations and the original source hashes.
Private paths, endpoint references and configured credential values are redacted.
No raw traces, logs or agent source are published.
