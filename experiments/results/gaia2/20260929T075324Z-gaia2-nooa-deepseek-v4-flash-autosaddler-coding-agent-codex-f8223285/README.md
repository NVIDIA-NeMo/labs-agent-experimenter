<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GAIA2 Codex control: validation and holdout test

| Measurement | Unchanged baseline | Candidate 11 | Delta |
| --- | ---: | ---: | ---: |
| Validation, 65 tasks | 24.36% (9 errors) | 30.75% (5 errors) | +6.39 percentage points |
| Test, 300 tasks | 28.64% (11 errors) | 26.39% (16 errors) | −2.25 percentage points |

All primary scores include errored trials as zero. The record also retains
scores excluding errors. Validation is the original in-loop measurement, not
an independent final rerun. Candidate 11 was the best validation candidate among
39 completed evaluations and was selected before inspecting holdout results.
The validation improvement did not transfer to the holdout set.

The optimizer stopped responding and was manually shut down. Its run remains
marked failed, with no normally submitted winner; the standalone test completed
all 300 tasks with no missing trials. Its 16 errors comprise 12 agent timeouts
and 4 verifier timeouts. The usage backfill recovers recorded token counts for
all 300 held-out trials, 2,535 trials across the 39 validation evaluations, and
the latest cumulative native Codex thread snapshot. Costs remain partial:
unrecorded calls and verifier completeness cannot be established. The reused
baseline test is excluded from this run's totals, and undated Codex usage is
not assigned to validation rounds.

## Provenance

- Original experiment configuration: `benchmarks/configs/gaia2-nooa-deepseek-v4-flash-autosaddler-coding-agent-codex.yaml` (MR 192).
- Original runner: `bdf5aaad0dbba073f8f254f2436cbed08b65d732`.
- Registry: `0f93dd1d67da77be32b8b483c125e4edb97c40a2`.
- Baseline: `gaia2-nooa@1.2`, source `81dd7d61538b052a456d310c072f981ca3843c36`.
- Candidate `agent.py` SHA-256: `8f21785779b8c9b3ceb826554a03f513825bb47c1be6b574dc462b2e119a1ceb`.
- Holdout evaluator: MR 217 at `c6edb56cd9ed1ffaa527f3f799f948ea93111481`.
- AutoSaddler split: 75 train / 65 validation / 300 test; one attempt,
  concurrency 50, agent timeout 2,400 seconds, DeepSeek V4 Flash AUT and GPT-5.6 Luna judge.
- Baseline test reused from durable run `20260928T085208Z-a8215f21`, after checking
  matching agent source digest, registry pin, model settings, all test task IDs,
  attempts, concurrency and timeout. Its provenance remains separate from this
  run's baseline validation measurement.

MR 217 was exercised through its real CLI, using the exact evaluation-11 source
copied into the saved-agent directory under `agent-1-invocation-0011`:

```bash
nemo agents experimenter benchmark evaluate agent-1-invocation-0011 \
  --split test --experiment <original-output-directory> \
  --config <evaluation-only-config-copy>
```

The evaluation-only config retained the complete original evaluation contract.
To accommodate MR 217's older parser, it omitted unused Codex
`min_optimization_cycles` and `target_validation_gain`, reduced unused
`max_evaluations` to 100, and made `cache_dir` absolute. These optimizer settings
are not used by split evaluation. The host explicitly exported `JUDGE_MODEL`
for Harbor's verifier. No improver or baseline reevaluation was run by this
command. The test summary checksum and evaluator revision are recorded in
`result.json`; raw task artifacts remain in the original run's
`evaluations/agent-1-invocation-0011/test/` directory.

This updates the existing promoted entry in the GAIA2 AutoSaddler overview group,
rather than adding a duplicate run.

The extraction command and its publication checks are documented in
[`experiments/README.md`](../../../README.md#backfilled-published-controls-and-autosaddler-runs).
The backfill adds only usage accounting and task usage annotations; published
scores, candidate selection and run identity are unchanged.
