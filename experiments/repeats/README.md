<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Repeat experiments

`digbench-nooa-astra-rationalizer-300-experimenter.yaml` repeats the Astra
Rationalizer study with `profile.optimizer.analyzer_config.rationalizer.max_solve_iterations: 300`.
The historical default remains 50; rationale verification remains at 30.

The contract retains 30 built candidates, the same 9/6/6 task split, DeepSeek
V4 Flash/high as the agent under test, Astra/medium as the Rationalizer, and
Terra/medium as the improver. Candidate evaluation uses nine concurrent tasks
and one attempt; baseline and heldout evaluation use six concurrent tasks and
three attempts. The nine-trial candidate concurrency matches the previous
submitted Astra study; the canonical blog template on `main` still uses six.

Reuse a completed compatible shared baseline. Reuse requires matching agent
source and evaluation behavior, datasets, model settings, attempts, retries,
and timeouts; an unchanged agent policy alone is insufficient. The published
Terra study predates an agent-exit error classification fix used for the Astra
study, so those baseline sources currently fail the strict compatibility check.
Resolve that evaluation difference before selecting the Terra baseline; do not
bypass the compatibility check.

Use a fresh submission and output directory. Do not resume the previous study
or copy its rationale cache, because that would reuse references produced
under the old budget. Prepared data and credentials follow the
[DiG-bench preparation instructions](../../benchmarks/digbench/README.md).
