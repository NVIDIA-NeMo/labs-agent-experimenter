<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Terminal-Bench 2.1

This recipe prepares the canonical Harbor tasks and runs the supplied NOOA agent.
Models, task splits, attempts, concurrency and optimization budgets live in the
experiment contracts:

- [Full experiment](../../experiments/terminal-bench-2-1-experimenter.yaml)
- [Nemotron subset experiment](../../experiments/terminal-bench-2-1-nemotron-3-5-super-vl-generalization.yaml)
- [Standalone five-task baseline](../../experiments/terminal-bench-2-1-nemotron-3-5-super-vl-baseline.yaml)

## Prepare and run

Complete the [OpenShell setup](../../docs/sandboxing.md#openshell-setup), follow the
[installation steps](../../README.md#install), and prepare the dataset once:

```bash
python benchmarks/terminal-bench-2-1/prepare.py
```

From the repository root, activate the environment and put `INFERENCE_API_KEY`
in the root’s untracked `.env`, which loads automatically.
Commit source and configuration changes before submitting a new run.

```bash
source .venv/bin/activate
experimenter benchmark check --config experiments/terminal-bench-2-1-nemotron-3-5-super-vl-generalization.yaml
experimenter benchmark submit --config experiments/terminal-bench-2-1-nemotron-3-5-super-vl-generalization.yaml
experimenter benchmark watch RUN_ID
```

Use the ID returned by `submit`. Add `--env-file /absolute/path/to/credentials.env`
to `check` and `submit` to select a different credentials file. See
[Run a benchmark](../../docs/run-a-benchmark.md) for scores, artifacts and resume.

## Dataset and execution contract

[prepare.py](prepare.py) pins the [upstream dataset](https://github.com/harbor-framework/terminal-bench-2-1/tree/7131e4375048a0e408a8fb404b5f499d726b695b),
reproduces the existing registry corrections, and verifies the frozen task digest.
It rejects an existing `datasets/` directory. Downloaded tasks and assets remain
Git-ignored and excluded from distributions; retain the upstream license and
notices, and do not use benchmark payloads as model-training corpora.

The contracts set `profile.force_build: false` to use declared prebuilt images;
Docker must be able to pull them. Tasks can still download external dependencies.
Baseline and candidate execution share the locked Python 3.13 installer and retain
the task's working directory. Agent source, inputs, outputs and traces live under
`/workspace`; benchmark files stay at their original paths.

The NOOA dependency and source provenance are pinned in [baselines/nooa/](baselines/nooa/). Its
model must be supplied through `AUT_MODEL_NAME`. Train/validation overlap in the
Nemotron subset contract is intentional. Its ten test tasks were sampled from
other canonical tasks with seed `20261016` and remain excluded from optimization.

Before a model smoke, verify canonical grading with a disposable oracle run:

```bash
harbor run --path benchmarks/terminal-bench-2-1/datasets/cancel-async-tasks --agent oracle --jobs-dir ./tmp/terminal-bench-2-1-oracle --n-concurrent 1
```

The oracle must score `1`. A model smoke additionally checks inference, tool use
and trace collection; `benchmark check` itself makes no inference requests.
