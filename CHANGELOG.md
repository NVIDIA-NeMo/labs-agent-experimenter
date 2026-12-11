<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Changelog

Notable changes to NeMo Experimenter are recorded here. Experimenter is a
research preview: interfaces and workflows may change between releases.

## 0.1.0 (2026-12-09)

Initial research-preview release. Requires Python 3.12 or 3.13 and pins
Harbor 0.20.0. To install exactly this version, clone the `v0.1.0` tag and
follow the [installation steps](README.md#install).

### Added

- **Evolutionary optimization loop** that improves an existing Python agent's
  prompts, tools, control flow, and model configuration. Each round selects
  survivors, diagnoses training failures, proposes and builds candidates, and
  evaluates them on validation; final selection includes the unchanged
  baseline. See [How it works](docs/how-it-works.md).
- **Sandboxed execution.** The optimizer runs in an NVIDIA OpenShell sandbox
  and task agents run in Harbor-managed containers, with validation tasks kept
  on the trusted host. See [Sandboxing](docs/sandboxing.md).
- **Codex session mode.** `experimenter codex` runs an adaptation of the loop
  as a Codex skill on your own Codex login, without OpenShell or optimizer
  endpoints. See [Run the loop in your own Codex session](docs/experimenter-codex.md).
- **Benchmark CLI.** `experimenter benchmark` checks, submits, watches,
  resumes, and evaluates runs. Recipes are included for a smoke fixture,
  DABstep, GAIA2, τ²-bench banking, DiG-bench, DataSpace, and
  Terminal-Bench 2.1. See [Run a benchmark](docs/run-a-benchmark.md).
- **Bring your own agent and benchmark** using Harbor tasks, an `ETHOS.md`
  specification, and framework skills for NOOA and LangChain. See
  [Bring your own agent and benchmark](docs/bring-your-own-agent-and-benchmark.md).
- **Results and dashboards.** Record completed runs, build a static local
  dashboard, and analyze saved traces. See
  [Results and dashboards](docs/results-and-dashboards.md).
- **Recorded results** for five benchmarks, with run records under
  `experiments/results/`. See the
  [Experimental setup at v0.1.0](https://github.com/NVIDIA-NeMo/labs-agent-experimenter/blob/v0.1.0/docs/experimental-setup.md).

### Configuration

- Model endpoints must be configured explicitly; there is no default
  endpoint. Set `INFERENCE_BASE_URL` and the credential variable named by
  each model connection (for example `INFERENCE_API_KEY`) in an untracked
  `.env`. See [Configuration](docs/configuration.md#model-connections).
