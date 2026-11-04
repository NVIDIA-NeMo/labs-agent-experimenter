<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GAIA2 AutoSaddler split: completed Experimenter run

Run `0f113da1-dbb0-44af-b3d4-a641e80c936f` completed 15 rounds and selected
`agent-76`. This is the continuation of partial dashboard record
`20260922T201544Z-49d81ccc`, not an independent optimization repetition. The
partial record and its partial trace-analysis report remain recoverable in Git
history. This completed snapshot replaces them because the dashboard rejects
duplicate optimization run/iteration identities, including unpromoted records.
It also replaces the partial snapshot in the overview comparison and measurement
group.

## Provenance

- Artifact root: `/mnt/nvme1/cschueller/experimenter/gaia2-autosaddler-experimenter-deepseek-v4-flash/20260922T194955Z`.
- Experimenter: `638e4e71970928b440d12e28786e9a3c5ae55231`.
- Baseline: `gaia2-nooa@1.0`, source `78b76575bfe2f0a8cacb5f0b0248f6d804b84abb`.
- Resumed registry variant: `85308a9c06f2bb085043f34601c2f648ae0297a2`.
- AUT: DeepSeek V4 Flash; 75 training, 65 validation, 300 holdout tasks.
- Resume used reconstructed local images, not bit-identical historical images.
  The baseline holdout was reused, not rerun on that reconstructed runtime.
- `run.started_at` is the final resume launch time. `run.finished_at` is the
  persisted iteration summary's timestamp after the winner holdout completed.
- Imported with `experiment_results.py record` from develop `d9cc2ca44`.
  The generator's evidence hashes and record identity are retained. The display
  name, completion timestamp, and two legacy holdout normalizations below are
  publication annotations applied after import; source artifacts were not edited.
- Post-run trace analysis was still running when this snapshot was imported and
  is not required for the recorded scores, lineage, or usage accounting.

## Legacy holdout normalization

This older runner reports mean reward **excluding** failed trials. The current
dashboard's summary importer assumes the runner reports mean over all expected
trials. Therefore the two imported test evaluations are corrected explicitly,
without modifying the original run or historical summaries:

| Evaluation | All tasks, errors = 0 | Excluding errors | Errors / tasks |
|---|---:|---:|---:|
| Winner validation | 0.5352024 | 0.5521929524 | 2 / 65 |
| Winner holdout | 0.39136087 | 0.4148701802 | 17 / 300 |
| Reused baseline holdout | 0.29337542 | 0.2993626735 | 6 / 300 |

The winner's 300 raw task results contain 283 scored trials with reward sum
`117.408261`; dividing by 300 gives `0.39136087`. The reused baseline conversion
is `0.2993626734693877 * 294 / 300 = 0.29337542`. Set `score` and
`score_including_errors` to these all-task values and `score_excluding_errors`
to the unmodified historical aggregate. Candidate train/validation scores are
already calculated from task evidence by the recorder and need no conversion.

Winner holdout errors: 10 agent timeouts, 6 runtime errors, 1 verifier timeout.
All 300 trial records are present. Holdout elapsed time: 6,735.07 seconds.

## One retry of errored holdout tasks (October 2)

The displayed winner test score now includes one additional attempt of each of
the original 17 errored tasks: **41.136087%**, with **3/300 remaining errors**.
This is performance with an error-retry policy, not an independent single-attempt
measurement or directly comparable retry treatment for the unchanged baseline.
The original **39.136087%**, 17-error evaluation is retained in agent-76's
`evaluation_history.test`; original run artifacts are unchanged.

Retry job `f04cc7d3-9903-4a48-aa44-15080d186bd2` ran from
2026-10-02 15:19:21 UTC to 16:04:13 UTC (2,691.93 seconds). The same candidate,
Experimenter revision, models, hydrated tasks, reconstructed images, 50-task
concurrency cap, 2,400-second agent timeout and 300-second verifier timeout were
used. No optimizer or candidate selection was rerun.

- Six retries scored 1; eight scored 0 without an error.
- Three still errored: time-0815 and ambiguity-0593 failed return-result schema
  validation; adaptability-0677 exceeded the agent timeout. Errors count as zero.
- Combined reward sum: `117.408261 + 6 = 123.408261`; denominator remains 300
  tasks, not 317 attempts. The 283 originally scored outcomes were not replaced.
- Excluding the three remaining errors gives `123.408261 / 297`; this is not the
  displayed primary metric. Total executed attempts were 317, with 20 errors
  across attempts; 3/300 describes the final task outcomes, not all attempts.

`holdout-error-retry.json` contains per-task retry outcomes, original error types,
source artifact SHA-256 hashes, image IDs and the comparison. Dashboard provenance
and the Test overview tooltip explicitly label the retry policy. Original import
identity/digests remain historical; the additive retry evidence has its own hash.
Usage accounting remains the original partial ledger and excludes retry usage.
