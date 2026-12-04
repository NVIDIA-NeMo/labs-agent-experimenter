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

Reuse the recovered baseline from the published Terra study. Pin the AUT source
including `harbor_wrapper.py` to that study's exact source; keep the strict
baseline identity checks. Import the recovered per-trial verifier outputs as
well as the summary, preserving attempts, trace evidence and failure statuses.
Training mean progress is 21.95%, validation 14.40%, and held-out 36.31%.
The original Terra optimization consumed the unrecovered 20.10% training mean;
correcting its reported baseline cannot change its past search decisions.

Search evaluations use the existing trusted bridge adapter, which already
classifies nonzero agent exits so verification runs. Direct held-out evaluation
retains the original baseline wrapper. Replay the frozen verifier on saved final
states to verify every score and recover any missing scores, preserving final
errors and all retries. This requires no additional model or game execution.

Use a fresh submission and output directory. Do not resume the previous study
or copy its rationale cache, because that would reuse references produced
under the old budget. Prepared data and credentials follow the
[DiG-bench preparation instructions](../../benchmarks/digbench/README.md).
