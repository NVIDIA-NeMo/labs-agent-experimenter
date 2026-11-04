<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bring your own agent and benchmark

An integration needs editable agent source, tasks the agent can run, and a verifier
that scores its behavior. Use [DABstep](../benchmarks/dabstep/README.md) as a template
for your integration: it provides a dataset preparation script, a file-based task environment, and an
agent wrapper.

This guide uses the same benchmark experiment configuration and commands as
[Run a benchmark](run-a-benchmark.md). First activate the installed environment
and complete [OpenShell setup](sandboxing.md#openshell-setup).

## 1. Prepare the agent

Create a benchmark directory in the repository with this layout:

```text
benchmarks/my-benchmark/
├── baselines/
│   └── nooa/     # Agent code, main.py, Harbor wrapper, locked dependencies, ETHOS.md
├── baseline.yaml # Named baseline paths and framework guidance
└── datasets/     # Shared prepared Harbor task folders
```

Adapt DABstep's [agent](../benchmarks/dabstep/baselines/nooa/) and
[Harbor wrapper](../benchmarks/dabstep/baselines/nooa/harbor_wrapper.py) to install and run
your agent. Keep datasets and credentials outside `baselines/nooa/`, which is copied into
each candidate workspace. Describe required behavior and constraints in `ETHOS.md`.

Select each independent baseline folder in the benchmark's `baseline.yaml`:

```yaml
variants:
  my-benchmark-nooa:
    source_path: baselines/nooa
    agent_spec_path: baselines/nooa/ETHOS.md
    framework_skills:
      - framework-skills/nooa-agent-authoring
      - framework-skills/nooa-tools-and-skills
```

Source and specification paths are relative to the benchmark folder. Framework
skill paths are relative to the repository root and must contain `SKILL.md`. Every
experiment selecting this local baseline inherits the same declarations, including
Codex control and regular Experimenter runs. `benchmark check` rejects missing or
out-of-repository skills. Omit `framework_skills` from a variant, or set it to
`[]`, for agents that need no framework guidance. Supplied NOOA baselines declare
the complete matching guidance set; see [skill provenance](../framework-skills/README.md).

The local benchmark workflow uses committed agent source. Commit your integration
and experiment configuration before running it.

## 2. Prepare tasks and scoring

Each Harbor task needs instructions, an execution environment, and a verifier
that produces a reward. DABstep's [preparation script](../benchmarks/dabstep/prepare.py)
and [task template](../benchmarks/dabstep/task-template/) show how to assemble
these into `datasets/`.

Choose training tasks for diagnosis and validation tasks for candidate selection.
Reserve separate held-out test tasks for final assessment. Build any required
task images and configure the agent's model access and any task-side models.

## 3. Create an experiment configuration

Copy `experiments/dabstep-experimenter.yaml` to
`experiments/my-benchmark-experimenter.yaml`. Keep the experiment configuration
separate from the task data. Set:

- `benchmark_path` to `../benchmarks/my-benchmark` (relative to the YAML file).
- `benchmark_name`, the single entry in `baselines`, and `profile_name` to names
  identifying your benchmark, agent, and experiment.
- `profile.tasks` to your training, validation, and test task IDs.
- Model endpoints, model names, allowed hosts, and required environment variables
  to your provider and task requirements.
- `profile.optimizer` objectives and budgets to the metrics your verifier emits
  and the amount of search you want to run.

Start with a small budget so you can inspect the first changes. Put credentials
in the repository root’s untracked `.env` file, which loads automatically, and declare the required variable names in
`envs_from_host`.

This YAML configures the complete benchmark experiment, including held-out test
evaluation.

## 4. Check and run

First verify that the unchanged agent executes and receives meaningful scores.
Copy your configuration to `experiments/my-benchmark-baseline.yaml`, set
`baseline_only: true`, remove `profile.optimizer`, `coding_agent`, `codex`, and any
`model_connections` settings, and give it
a distinct `profile_name`.

From the repository root, after committing your source and configurations:

```bash
CONFIG=experiments/my-benchmark-baseline.yaml
experimenter benchmark check --config "$CONFIG"
RUN_ID=$(experimenter benchmark submit --config "$CONFIG")
experimenter benchmark watch "$RUN_ID"
experimenter benchmark evaluations "$RUN_ID"
```

Once the baseline works, set `CONFIG=experiments/my-benchmark-experimenter.yaml`
and repeat the commands to run optimization.

## Output and resume

Follow [Run a benchmark](run-a-benchmark.md) to locate artifacts, inspect the
selected agent and `OPTIMIZATION.md`, and resume an interrupted run. Compare the
selected agent's held-out test results with the baseline's results.

For additional model settings, framework skills, or replacement components, see
[Configuration](configuration.md).
