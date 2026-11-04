<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DataSpace AutoSaddler: selected winner holdout evaluation

The previously validation-selected winner, **agent-17**, was evaluated on the
16-task held-out test split on October 7, 2026. Its score is **62.5% (10/16)**:
10 successes, five scored failures, and one harness error counted as zero.
All 16 task identities match the published test manifest. No test-based candidate
selection, task exclusion, or selective retry replacement was performed.

The error is `RewardFileNotFoundError` on `task_182`; no verifier reward was
produced. Excluding that trial would yield 66.67% (10/15), which is retained only
as the explicitly error-excluding diagnostic value, not the displayed primary
score. The primary denominator remains 16.

The evaluation took 5,162.57 seconds (about 86 minutes), with a concurrency cap
of 30, agent timeout multiplier 3.0 and verifier multiplier 1.0. It ran via a
post-optimization heldout adapter submission:
`exp_20261007a517e789679791df76604da6`.

`holdout-evaluation.json` contains sanitized per-task rewards/error types, trial
IDs, source checksums, selection, and execution-limit provenance. Full traces,
credentials, environment values, absolute host paths, and error stack traces
are intentionally not published. The original local evidence is retained by the
run operator in `dataspace-autosaddler-heldout-20261007`.

`result.json` records the same test evaluation on the selected winner and
candidate agent-17 so the overview, test comparison, and candidate detail agree.
The existing overview promotion already includes this run. Validation selection,
the 11/17 validation score, and the historical reused baseline are unchanged.
The historical baseline was not rerun. The post-optimization runtime is not
asserted to be identical to that historical baseline's runtime.

Original optimization source pins and optimization-wide usage remain unchanged.
The new test evaluation includes its own tokens and elapsed time; it does not
silently amend the separately recorded optimization token accounting.
