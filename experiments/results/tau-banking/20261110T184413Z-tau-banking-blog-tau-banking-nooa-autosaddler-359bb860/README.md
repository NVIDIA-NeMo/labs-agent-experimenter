<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Tau Banking AutoSaddler: repeat versus previous run

This is the second completed AutoSaddler study on Tau Banking. The earlier run is published in [PR #11](https://github.com/NVIDIA-NeMo/labs-agent-experimenter/pull/11). Both use the NOOA agent under test with DeepSeek V4 Flash, a 30-proposal budget, the same task splits, three baseline/test attempts per task, and one validation attempt per optimized candidate.

| Metric | Previous run (November 3) | Repeat (November 10) |
|---|---:|---:|
| Optimizer | AutoSaddler | AutoSaddler |
| Proposal budget, excluding seed | 30 | 30 |
| Native winner | agent-6 | agent-3 |
| Baseline held-out success | 26/84 (30.95%) | 17/84 (20.24%) |
| Winner held-out success | 17/84 (20.24%) | 25/84 (29.76%) |
| Winner minus its own baseline | -10.71 percentage points | +9.52 percentage points |
| Baseline validation success | 22/84 (26.19%) | 16/84 (19.05%) |
| Winner validation success | 8/28 (28.57%) | 11/28 (39.29%) |
| Winner held-out harness errors / retries | 0 / 0 | 0 / 0 |

The repeat winner solves eight more held-out attempts (+9.52 percentage points) than the earlier winner. Each held-out evaluation covers the same 28 tasks with three attempts per task; validation guided selection and held-out results did not select the winners.

The repeat used a fresh baseline and a different repository revision. The baseline itself changed by nine successes (26/84 to 17/84), so this comparison does not isolate optimizer variance. Native winners, tie selection where applicable, failures, and measured scores are preserved. See [verification.json](verification.json) for the repeat's audit and source revision.
