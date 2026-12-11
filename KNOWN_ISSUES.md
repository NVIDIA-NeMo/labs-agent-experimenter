<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Known issues

Experimenter is a research preview. Review generated code, evaluation results,
and run records before relying on them. This page describes current
limitations and practical ways to work with them; it is not an exhaustive bug
tracker.

## Reported results come from earlier revisions

The runs behind the README results started between October 29 and November 23,
2026, on earlier revisions of Experimenter, and have not been repeated on the
current revision. Most methods have a single
optimization run per benchmark; only DABstep has three runs per method, and Tau
Banking three AutoSaddler runs. Methods are not matched for elapsed time or token
usage. Some runs have documented evaluation differences, such as Tau Banking
baselines measured under different conditions.

The run records reflect the environment they were produced in, including its
models, endpoints, and source revisions. The GAIA2 runs predate a fix for
multi-turn scenarios, which affects 92 of the 300 test tasks, so the current
GAIA2 recipe does not reproduce their conditions. DiG-bench results are
preliminary.

**What to do:** Treat the recorded scores as reference points, not
reproducible guarantees. To reproduce a run, use its recorded revisions and
configuration with equivalent model access. See
[Experimental setup](docs/experimental-setup.md#run-records-and-reproduction).

## Results vary between runs

The optimizer and most agents under test call live models, so repeated runs
can propose different changes and reach different scores. A completed run may
select the unchanged baseline.

**What to do:** Compare the selected agent's held-out test scores with the
baseline and inspect its changes before claiming an improvement. For method
comparisons, reuse a shared baseline. See
[Results and dashboards](docs/results-and-dashboards.md#inspect-a-run).

## The Codex loop does not guarantee step order

In `experimenter codex`, the model decides each next step. Long runs can skip,
reorder, or cut short a step, and repeated runs can take different steps, so
results may be worse than the standard loop's. Its lever examples are also
written for NOOA agents.

**What to do:** Check the run and `audit.json` after finalizing, and use the
standard loop for results you report or compare. See
[Run the loop in your own Codex session](docs/experimenter-codex.md#7-check-the-run)
and [Still NOOA-specific](docs/experimenter-codex-maintenance.md#still-nooa-specific).

## Live-model and sandbox tests are opt-in

The default test selection is hermetic. Suites that need live models, Docker,
or OpenShell are excluded unless selected by pytest marker.

**What to do:** Run them in a disposable environment following the
[Smoke benchmark](benchmarks/smoke/README.md) and [Contributing](CONTRIBUTING.md).

## Report an issue

Open a GitHub issue with the command, configuration, expected behavior,
observed behavior, and relevant output. Remove credentials and private data.
Report security vulnerabilities as described in [SECURITY.md](SECURITY.md).
