<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Search strategies

[How it works](../how-it-works.md) explains how the default evolutionary search
uses evaluation, diagnosis, proposals, and candidate construction. This guide
covers the settings that control its cost and reproducibility.

## How to customize

The experiment configuration limits rounds, surviving candidates, and proposals
per round. The [smoke configuration](../../experiments/smoke-experimenter.yaml) and
[benchmark contract](../../experiments/digbench-experimenter.yaml) provide starting
configurations. See [Choose components](../configuration.md#choose-components) for where
these fields belong.

| Setting | Controls |
| --- | --- |
| `max_rounds` | Maximum number of search rounds after baseline evaluation. |
| `max_survivors` | Maximum candidates selected to develop each round. |
| `max_proposals` | Maximum proposals per round; failed builds can yield fewer candidates. |
| `max_candidates` | Total successfully built candidates, excluding the baseline and failed builds. Set `max_rounds: null` to use this limit. |
| `max_train_batch_tasks` | Training batch size; `null` uses the full split. |
| `train_batch_seed` | Reproducible training samples, together with the round number. |
| `trajectory_scorer` | Optional process scoring; `null` disables it. |
| `terminator` | Optional early stopping; `null` disables it. |

In batch mode, all survivors receive the same sampled tasks within a round. The
sample is determined by the seed and round number. In full-split mode, completed
training results can be reused for unchanged survivors. Keep task sampling,
seeds, models, attempts, and budgets fixed when comparing experiments.

Disabling the terminator leaves the hard round limit and the absence of proposals
as stopping conditions. Reaching an objective target alone then does not stop the
loop. The smoke example's short configuration uses this mode.

## Output and resume

The evolution tree retains candidate source references, ancestry, proposals,
scores, analyses, and build rejections. Read those together: a proposal can fail
to build, and a built candidate can regress on validation. Final selection can
return the unchanged baseline.

An interrupted search can resume from saved progress. Source, tasks, settings,
and required artifacts must remain consistent with the original experiment;
see [Output and resume](../bring-your-own-agent-and-benchmark.md#output-and-resume).

The round and total candidate limits are alternative stopping conditions. `max_candidates` counts the retained history, including candidates later rejected by selection, and caps the final proposal batch to the remaining budget.

## Other strategies

The [AutoSaddler](https://github.com/microsoft/AutoSaddler) adapter uses a separate upstream search loop, with its own
diagnosis, patching, validation, and stopping policy. The component descriptions
in this documentation explain the default evolutionary strategy. Alternative
strategies can be added as described in [Write a component](../configuration.md#write-a-component).

Source: [evolutionary strategy](../../src/experimenter/experimenter/strategies/evolutionary.py),
[AutoSaddler adapter](../../src/experimenter/experimenter/strategies/autosaddler.py).

AutoSaddler uses `strategy_config.max_candidate` (default 200) to count successfully built candidates, including training-gate rejections, while excluding the baseline and failed builds. The count is checkpointed and restored on resume. `max_metric_calls` remains an independent stopping condition; either limit can be disabled with `null`. Saved engine state without its built-count checkpoint cannot safely resume this limit.
