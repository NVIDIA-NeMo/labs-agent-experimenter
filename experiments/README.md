<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment configurations

The YAML files in this directory define benchmark runs: starting agents, task
splits, model settings, and optimization budgets.

The [DABstep Codex control results](codex-dabstep-results-20261116.md) compare three
completed searches, with two completed test evaluations and one pending test.

- [Run a benchmark](../docs/run-a-benchmark.md): choose a configuration, launch a run,
  inspect results, and resume.
- [Bring your own agent and benchmark](../docs/bring-your-own-agent-and-benchmark.md): prepare an integration.
- [Experimental setup](../docs/experimental-setup.md): configurations behind the reported results.
- [Results and dashboards](../docs/results-and-dashboards.md): export and maintain results.

For method comparisons, shared baseline reuse is strongly recommended. The
[benchmark workflow](../docs/run-a-benchmark.md) describes baseline submission
and reuse. The [smoke quick start](../README.md#run-the-smoke-benchmark) evaluates
its baseline within the benchmark run.

[DigBench with an Astra Rationalizer](digbench-astra-rationalizer-experimenter.yaml)
uses Terra by default and Astra for reference rationales. Luna is explicitly
assigned to convergence checking, goal-tree generation, and trajectory scoring.
It keeps the task splits, agent model, and search budgets of
[the standard DigBench run](digbench-experimenter.yaml), with a separate profile name.
