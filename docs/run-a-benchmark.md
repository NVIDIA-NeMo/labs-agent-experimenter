<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Run a benchmark

Use this workflow for any provided benchmark. First
[install Experimenter and activate its environment](../README.md#install),
then complete the [OpenShell setup](sandboxing.md#openshell-setup).
Run the commands below from the repository root.

## 1. Choose and prepare a benchmark

Follow the preparation guide for your benchmark, then use its example configuration.

| Benchmark and preparation | Tasks | Experimenter configuration |
| --- | --- | --- |
| [Smoke benchmark](../benchmarks/smoke/README.md) | 9 local tasks in the repair scenario | [YAML](../experiments/smoke-experimenter.yaml) |
| [DiG-bench](../benchmarks/digbench/README.md) | 21 public games | [YAML](../experiments/digbench-experimenter.yaml) |
| [DABstep](../benchmarks/dabstep/README.md) | 454 financial-data tasks | [YAML](../experiments/dabstep-experimenter.yaml) |
| [GAIA2](../benchmarks/gaia2/README.md) | 800 public simulated-environment scenarios | [YAML](../experiments/gaia2-experimenter.yaml) |
| [DataSpace](../benchmarks/dataspace/README.md) | 60 public-reference data-analysis tasks | [YAML](../experiments/dataspace-experimenter.yaml) |
| [Terminal-Bench 2.1](../benchmarks/terminal-bench-2-1/README.md) | 89 terminal tasks | [YAML](../experiments/terminal-bench-2-1-experimenter.yaml) |
| [Tau Banking](../benchmarks/tau-banking/README.md) | 97 banking scenarios | [YAML](../experiments/tau-banking-experimenter.yaml) |

Each guide covers dataset preparation, the baseline agent, and any benchmark-specific
credentials, task images, simulators, or judges. To integrate another benchmark or
agent, use [Bring your own agent and benchmark](bring-your-own-agent-and-benchmark.md).

## 2. Configure the experiment

Choose the configuration path once; the remaining commands are the same for every
benchmark. For example:

```bash
CONFIG=experiments/digbench-experimenter.yaml
```

Review the starting agent, training/validation/test task IDs, model connections,
and optimization budget in that YAML. Training and validation guide optimization;
test tasks assess the selected agent afterward. Adapt model endpoints and names
to your provider, including task-side models described in the benchmark guide.

Put the required credentials in an untracked `.env` file in the repository root.
Commands load it automatically. Benchmark task templates read
`INFERENCE_BASE_URL` from the host environment for task-side models and have no
default endpoint, so set it there too, for example
`INFERENCE_BASE_URL=https://your-model-server/v1`. The bundled experiment
configurations reference it as `${INFERENCE_BASE_URL}`; each `${NAME}` is read
from the environment when the configuration loads, and an `allowed_hosts` entry
that is a URL allows its host. Commit any source or configuration edits before submitting
so the run records their revision. Use a distinct `profile_name` for a new configuration.

A configuration with `improver: experimenter-codex` runs the Experimenter's loop
driven by Codex instead of NOOA's code, unattended and without OpenShell; see
[Unattended and benchmark runs](experimenter-codex.md#unattended-and-benchmark-runs).

## 3. Check and launch

Shared baseline reuse is optional but strongly recommended when comparing methods.
Contracts can enforce it with [`require_shared_baseline: true`](configuration.md#shared-baseline-policy).
Otherwise, a run without reuse logs a warning and evaluates its own baseline. To reuse one,
first choose a matching baseline-only configuration. For the DiG-bench example:

```bash
BASELINE_CONFIG=experiments/digbench-baseline.yaml
experimenter benchmark check --config "$BASELINE_CONFIG"
BASELINE_RUN_ID=$(experimenter benchmark submit --config "$BASELINE_CONFIG")
experimenter benchmark watch "$BASELINE_RUN_ID"
experimenter benchmark artifacts "$BASELINE_RUN_ID"
```

Wait for completion, then locate the family directory containing
`resolved-config.yaml` and `baseline/summary.json` in those artifacts. For the
example above, the family is `<output>/digbench/<profile_name>/<baseline_id>`.
For other benchmarks, [create a matching baseline-only configuration](results-and-dashboards.md#reuse-a-baseline).

Check the optimizer's prerequisites and submit it with the completed baseline:

```bash
BASELINE_FAMILY=/path/to/completed/baseline-family
experimenter benchmark check --config "$CONFIG"
RUN_ID=$(experimenter benchmark submit --config "$CONFIG" \
  --reuse-baseline-from "$BASELINE_FAMILY")
experimenter benchmark watch "$RUN_ID"
```

`check` verifies prerequisites without running evaluations. `submit` starts a
background worker and returns its run ID. Keep that ID for inspection and resume;
`watch` follows progress. Default output and cache directories work without
configuration; see [Local storage and progress](results-and-dashboards.md#local-storage-and-progress)
to choose other locations.

Use the same `BASELINE_FAMILY` for every method in a comparison. Unchanged
agent-0 train and validation evaluations reuse its saved evidence, including train
minibatches. Changed candidates are evaluated normally. Missing or incompatible
baseline evidence supplied through the option stops optimization.

If the contract does not require reuse, omit the option to evaluate a new baseline:

```bash
RUN_ID=$(experimenter benchmark submit --config "$CONFIG")
```

A prepared local baseline can also supply a subset of its original cases. Each
requested task must remain in the same split and have identical files. Both the
historical and current dataset directories must be available and match their
recorded digests. Scores are recomputed from the selected saved trials, retaining
every attempt and failure; no agent-0 evaluations are repeated.

## 4. Inspect the result

```bash
experimenter benchmark status "$RUN_ID"
experimenter benchmark evaluations "$RUN_ID"
experimenter benchmark artifacts "$RUN_ID"
```

`status` shows the run state and output location. `evaluations` shows saved scores;
add `--tasks` for individual task results. `artifacts` lists saved files. Inspect
`OPTIMIZATION.md` for the search summary and the candidate source directories for
the code changes.

A completed optimization may select the unchanged baseline. Compare the selected
agent's held-out test score with the baseline's score to assess improvement.
The benchmark workflow evaluates both after selection.

To repeat a candidate's evaluation after fixing an infrastructure problem:

```bash
experimenter benchmark evaluate agent-1 --split test --experiment "$RUN_ID" --rerun
```

Replace `agent-1` with the candidate to evaluate. Without `--rerun`, `evaluate`
reuses the saved summary, including any harness errors. With `--rerun`, it
archives the previous attempt and repeats the entire split using the same
configuration. Interrupted evaluations also require `--rerun`; individual trials
are not resumed. Previous attempts remain under
`evaluations/<agent>/<split>-history/`.

## 5. Resume an interrupted run

```bash
experimenter benchmark resume "$RUN_ID"
experimenter benchmark watch "$RUN_ID"
```

Resume the saved run with its original configuration and artifacts. Submit a new
run when changing the experiment.

For exporting results or building a dashboard, see
[Results and dashboards](results-and-dashboards.md).
For the configurations behind the README figure, see
[Experimental setup](experimental-setup.md).
