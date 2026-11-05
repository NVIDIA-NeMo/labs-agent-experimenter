<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Known issues

Experimenter is a research preview. Review generated code, evaluation results,
and run records before relying on them. This page describes current
limitations and practical ways to work with them; it is not an exhaustive bug
tracker.

## Reported results have not been revalidated

The results in the README predate the standalone refactor and have not yet been
revalidated on the current implementation. Each figure reports one optimization
run per method and benchmark, and methods are not matched for elapsed time or
token usage. Some runs have documented evaluation differences, such as retried
test tasks or baselines measured under different conditions.

The run records reflect the environment they were produced in, including its
models, endpoints, and source revisions. The current GAIA2 and DataSpace
recipes recreate the public data, but their baseline agents are not copies of
the agents used for the recorded results.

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

## The standard loop requires Docker and OpenShell

Optimizer runs need Docker Engine, OpenSSH, `rsync`, and a connected OpenShell
gateway, plus your own OpenAI-compatible model endpoints. The launcher builds
the optimizer image from your Git checkout, so uncommitted changes are not
included.

**What to do:** Complete [OpenShell setup](docs/sandboxing.md#openshell-setup),
configure [model connections](docs/configuration.md#model-connections), commit
local changes, and run `experimenter benchmark check` before submitting.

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
