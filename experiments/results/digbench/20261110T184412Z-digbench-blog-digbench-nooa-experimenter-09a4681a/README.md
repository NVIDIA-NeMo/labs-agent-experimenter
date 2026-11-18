<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DiG-bench: Experimenter with Terra Rationalizer

The unchanged native winner is **agent-23**, selected after 30 scored optimizer candidates. The 35 persisted candidate records include the seed and four unmeasured records; those four are not additional scored budget.

## Held-out comparison

Both evaluations cover the same six held-out games with three attempts each.

| Metric | Shared baseline | Winner |
|---|---:|---:|
| Mean per-task progress (optimizer comparison metric) | 36.31% | 19.96% |
| Total solved levels / available levels | 59/171 (34.50%) | 35/171 (20.47%) |
| Average levels beaten per attempt | 3.28 | 1.94 |
| Fully solved games | 1/18 | 0/18 |
| Final agent/harness errors | 0/18 | 11/18 |
| Finalized attempts | 18/18 | 18/18 |

Mean per-task progress weights games equally. The standalone baseline dashboard uses the existing levels-solved adapter, which weights individual levels equally. These are distinct metrics.

Validation mean progress was 14.40% for the shared baseline (18 attempts) and 16.13% for agent-23 (six attempts). Validation guided selection; the held-out result is lower than baseline.

## Score recovery and limits

The exact original frozen verifier was replayed on all 333 saved final runtime states. A separate command-line replay reproduced every score. All 321 existing score vectors matched; only 11 missing held-out vectors and one missing baseline training vector were recovered. All 40 job aggregates were independently checked, and 1,309 protected source files remained unchanged.

The 11 held-out failures exhausted the model's context window. Their failure statuses and all 27 physical retries remain reported. Replay restores partial credit from authoritative saved states; it does not turn failures into successes. Held-out mean progress before recovery was 6.94%.

The missing baseline training score had already influenced optimization feedback. Its recovered training mean is 21.95% instead of 20.10%, but replay cannot undo possible effects on search. Original seed training feedback is retained in evaluation_history. Auxiliary GRA scoring persisted 148/264 candidate-item scores; four wholly unscored criteria (46.67% of configured weight) contributed zero without renormalization. Agent-23 was uniquely highest on primary validation progress, so trajectory tie breakers were not needed; native selection is preserved. Optimization AUT token coverage is partial, so this publication makes no complete-cost efficiency claim.

See [verification.json](verification.json) for per-trial level counts, state hashes, and verification coverage. Raw game states, execution logs, agent source, traces, credentials, internal endpoints, and machine paths are not included.
