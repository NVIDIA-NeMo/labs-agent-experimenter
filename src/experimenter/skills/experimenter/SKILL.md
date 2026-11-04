---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
name: experimenter
description: Improve an existing agent's source or harness against explicit Harbor-compatible training and validation datasets, and review a validated winner.
triggers:
  - run experimenter
  - improve an agent with evaluation data
  - improve an agent on a benchmark dataset
  - validate an experimenter candidate
  - improve an agent harness
  - optimize an agent from train and validation splits
compatibility: requires the standalone experimenter package, direct model connections, and Docker for Harbor tasks; OpenShell additionally requires a connected gateway.
maturity: beta
license: Apache-2.0
user-invocable: true
allowed-tools: [Bash, Read, Write]
---

# Experimenter

Use Experimenter to improve an existing agent's workflow, tools, state, or
runtime behavior. It evaluates a baseline, proposes source changes, and selects
a winner using independent validation data.

## 1. Prepare inputs

Before starting, obtain:

- Agent source with locked dependencies, from a local directory or Git revision.
- An `ETHOS.md` describing the agent's goal, scope, tools, evaluation contract,
  and access constraints, without secret values.
- Versioned Harbor-compatible train and validation datasets with a reliable
  verifier. Keep any final test split separate from candidate selection.
- A baseline smoke check that proves the agent runs, scores, and writes its
  expected artifacts and traces.

Keep validation independent from training. Preserve canonical tasks and splits;
never edit evaluation data to make a candidate win.

## 2. Install and configure models

From the Experimenter project directory:

```bash
uv sync --frozen --all-packages
uv run --frozen experimenter --help
uv run --frozen experimenter components
```

Stop if installation or either verification command fails. Configure direct
model roles using the [README](../../../../README.md#configure-model-access).
Set `EXPERIMENTER_DEFAULT_MODEL`, `EXPERIMENTER_DEFAULT_ENDPOINT`, and
`EXPERIMENTER_DEFAULT_CLIENT`. `EXPERIMENTER_DEFAULT_API_KEY_ENV` names an
existing credential environment variable; keep secret values out of profiles,
configuration, logs, and Git. The fast role reuses the default connection when
unconfigured. If supplying any fast-role setting, also supply its model name.

Commands automatically load the checkout root’s `.env`, overriding matching shell values.
Profiles load a sibling `.env` only for additional values not already set. Configure
the agent-under-test credentials separately.

## 3. Create a profile and check it

Create `optimizer.yaml` beside the source and datasets:

```yaml
agent: example-agent
agent_source: ./agent
ethos: ./ETHOS.md
datasets:
  train: ./datasets/train
  validation: ./datasets/validation
```

Paths resolve relative to the profile. Prepared
tasks with an allowlist agent policy can add only the required model or tool hosts
through `datasets.allowed_hosts`; Harbor forwards these as `extra_allowed_hosts`.
The default host list is empty. Preserve the task packages and reviewed agent
network policy.

```bash
uv run --frozen experimenter doctor --profile path/to/optimizer.yaml --check-model-connectivity
```

Resolve every required failure before continuing. The connectivity option makes
one small, potentially billable request per distinct connection, with a
20-second timeout. It verifies host model access; OpenShell separately verifies
the sandbox provider route.

## 4. Run a bounded smoke experiment

Use copied, representative train and validation subsets for an inexpensive
workflow check. Record the selected task IDs. Select real improvements using
the full validation split.

Create `smoke.yaml`:

```yaml
max_rounds: 1
min_rounds_before_stopping: 1
max_survivors: 1
max_proposals: 1
max_trajectory_tasks: 2
max_train_batch_tasks: 4
trajectory_scorer: null
terminator: null
builder_config:
  max_fix_attempts: 1
outcome_evaluator_config:
  n_attempts: 1
```

Publication is disabled by default and must remain disabled for OpenShell. The builder's
architecture-document budget is separate from evaluation and defaults to 100
iterations. Bound rounds, candidate counts, task counts, and model usage before
a real experiment.

The optimizer can execute model-written commands. Use a disposable environment
and dedicated credentials. For OpenShell, follow the
[OpenShell setup](../../../../docs/sandboxing.md#openshell-setup)
before running the optimizer. Its trusted host bridge owns Docker
task containers and credentials remain in model providers. Use the strict policy
on native Linux.

```bash
uv run --frozen experimenter run \
  --profile path/to/optimizer.yaml \
  --config path/to/smoke.yaml \
  --experiment-dir path/to/experiment
```

Use a persistent terminal and retain the run log. For a Git source with a selected
ref, use a URL containing `.git@<ref>`. Local sources keep candidates in experiment
artifacts. Record source/dataset revisions, settings, and the result directory.

## 5. Verify and review

Inspect `<experiment-dir>/eval-and-optimize/run.json`, candidate directories under
`eval-and-optimize/agents/`, per-trial results, and `OPTIMIZATION.md`. Review the
winner's downloaded source changes and validation results. Keep the baseline
source intact. Perform any final held-out test comparison
manually, outside candidate selection.

Resume an interrupted run using the same `--experiment-dir`, source, datasets,
and configuration. Use a new directory for materially different inputs. Invalid
checkpoint state raises an error; investigate it rather than treating the partial
directory as a fresh run. Resolve required `doctor` failures before retrying.

For the maintained local/OpenShell repair check, follow the
[Smoke benchmark](../../../../benchmarks/smoke/README.md).
