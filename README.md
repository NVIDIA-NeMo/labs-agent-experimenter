<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<div align="center">

# NeMo Agent Experimenter

**Automatically improve agents through evolutionary code search and controlled experiments.**

[![Python 3.12–3.13](docs/assets/python-badge.svg)](pyproject.toml)
[![License: Apache 2.0](docs/assets/license-badge.svg)](LICENSE)
[![Research software](docs/assets/research-badge.svg)](#quick-start)

**🚀&nbsp;[Quick start](#quick-start)** &nbsp;&nbsp;|&nbsp;&nbsp; **📖&nbsp;[How it works](docs/how-it-works.md)** &nbsp;&nbsp;|&nbsp;&nbsp; **📊&nbsp;[Results dashboard](https://nvidia-nemo.github.io/labs-agent-experimenter/)** &nbsp;&nbsp;|&nbsp;&nbsp; **📝&nbsp;[Blog post](https://nvidia-nemo.github.io/Applied-Research/dev-notes/posts/2026-12-08-ten-lessons-from-building-nemo-agent-experimenter/)**

</div>

NeMo Agent Experimenter automatically improves a Python agent given a dataset of
tasks through measured code changes. It uses sub-agents in an evolutionary
optimization loop to optimize the entire agent: prompts, tools, control flow, and
LLM configurations.

Experimenter is a research preview. Interfaces and workflows may change;
review generated code and evaluation results before relying on them.

See [known issues](KNOWN_ISSUES.md) for current limitations and practical guidance.

<a id="results"></a>

## 📊 Results

We compare Experimenter with a Codex coding-agent control and AutoSaddler on DABstep,
Tau Banking, and GAIA2, using the same candidate budget per benchmark. Experimenter
improves the held-out score on all three and ranks first on each. The Codex control
iteratively edits the baseline agent using training-task evidence and validation feedback.

> [!NOTE]
> The DABstep optimization runs started November 6–18, 2026, and the Tau Banking
> runs started October 30–November 18, 2026. GAIA2 was rerun December 5–10, 2026,
> after fixing a benchmark bug that prevented follow-up user messages from reaching
> the agent.

Run records, source revisions, and evaluation settings are listed in
[Experimental setup](docs/experimental-setup.md#run-records-and-reproduction).

![Held-out test scores on DABStep, τ-Banking, and GAIA2, with measured baselines in light gray and improvements in color.](docs/assets/optimization-results.svg)

**Figure 1.** *Held-out test scores. Light gray shows the mean paired baseline;
color shows the mean change in percentage points (pp). Runs have equal weight,
and error bars show ±1 sample standard deviation across optimization runs
when available. Baselines are measured separately or reused where documented.*

See [Experimental setup](docs/experimental-setup.md) for benchmark configurations,
evaluation methodology, and reproduction instructions.

<a id="how-experimenter-works"></a>

## ⚙️ How Experimenter works

An **agent** combines a language model with a **harness**: the code that manages
prompts, tools, control flow, and context. Experimenter improves agents by modifying
their harness and model configuration, including model selection, while leaving
model weights unchanged.

Task scores reveal failures, but diagnosing their causes requires inspecting
execution traces and source code. Proposed changes then need controlled evaluation
to establish whether they generalize beyond the examples that motivated them and
preserve existing capabilities. Repeating this process manually is time-consuming.
When several changes interact, it can be difficult to determine which change
caused an improvement or regression.

Experimenter automates this process through diagnosis-guided evolutionary
search over an existing agent's source code and configuration. We call the agent
being optimized the **agent under test (AUT)**. Experimenter's own sub-agents
investigate training failures, propose hypotheses, and implement candidate changes.
The framework owns evaluation,
search budgets, and candidate provenance, keeping each hypothesis distinct from
its implementation and measured results.

To set up an experiment, you provide the AUT’s source code, a dataset of tasks,
and an evaluation procedure that runs the agent and scores its performance.
Each experiment defines performance objectives, such as task success or cost,
and regression constraints for behavior that should be preserved. Training tasks
help explain failures and suggest changes. Validation tasks guide which
candidates to develop during the search. A separate held-out test set assesses
the selected agent afterward.

The search starts from baseline train and validation results. Reusing a shared
baseline is strongly recommended for method comparisons; runs can also evaluate
their own baseline. The search then proceeds in rounds:

1. **Select survivors.** Choose candidates to develop further using validation
   scores, while retaining diverse approaches.
2. **Evaluate on train.** Reuse shared results for the unchanged baseline when supplied. Run
   modified survivors on training tasks and save their scores and execution traces.
3. **Diagnose.** Inspect the training results, traces, and source code to identify
   causes of failure.
4. **Propose.** Use the diagnoses and previous attempts to form
   hypotheses. Each proposal names a surviving candidate to build from and
   explains what to change and why it should help.
5. **Build.** Implement each proposal in an independent source copy. Run the
   modified agent on relevant training tasks to test whether the change addresses
   the diagnosed failure.
6. **Evaluate on validation.** Measure new candidates on validation tasks under the
   same evaluation protocol. These results guide selection in the next round.

![Baseline evaluation followed by survivor selection, training evaluation, failure diagnosis, proposals, candidate builds, and validation.](docs/assets/method.svg)

**Figure 2.** *In each round, Experimenter selects survivors, diagnoses training
failures, and builds proposed improvements. Validation results guide the next round; final selection includes
the unchanged baseline.*

The search ends when its budget is exhausted, no proposals remain, or an optional
stopping rule is met. Final selection considers the recorded candidates alongside
the unchanged baseline. The result is a selected agent implementation and an
experiment record linking diagnoses, proposals, source changes, and evaluation
results.

[How it works](docs/how-it-works.md) explains the components, selection
criteria, and stopping rules in detail.

<a id="quick-start"></a>

## 🚀 Quick start

### Prerequisites

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).
The host also needs Docker Engine, OpenSSH, `rsync`, and a connected NVIDIA
OpenShell gateway. Complete [OpenShell setup](docs/sandboxing.md#openshell-setup)
before running an optimizer.

> [!NOTE]
> Without OpenShell or optimizer model endpoints, you can run an adaptation of the
> loop in your own Codex session instead; see
> [Alternative: run the loop in your own Codex session](#alternative-run-the-loop-in-your-own-codex-session).

> [!WARNING]
> Experimenter is research software that executes model-generated code. This
> code may take unwanted actions, including sending private data to external
> services, deleting files, or modifying its environment or evaluation code.
> OpenShell isolates the optimizer, and Harbor runs task agents in separate
> containers. Follow [Sandboxing](docs/sandboxing.md) to configure
> filesystem and network restrictions and understand the execution boundaries.

### Install

From your Experimenter checkout:

```bash
uv venv
source .venv/bin/activate
uv sync --all-packages

experimenter --help
```

The commands below assume this environment is active. In a new terminal, run
`source .venv/bin/activate` again from the repository root.

### Configure model access

Create an untracked `.env` file in the repository root:

```dotenv
INFERENCE_BASE_URL='https://your-model-server/v1'
INFERENCE_API_KEY='<your-api-key>'
```

Experimenter loads this file automatically. The
[smoke configuration](experiments/smoke-experimenter.yaml) selects the optimizer
models and reads their OpenAI-compatible endpoint from `INFERENCE_BASE_URL`; there
is no default endpoint. Its model IDs are routes on NVIDIA's inference gateway. To
use another provider, edit its model connections and credential variable; see
[Configuration](docs/configuration.md#model-connections).

### Run the smoke benchmark

The bundled agent answers questions about local records but cannot aggregate
hours. Experimenter tries to add that capability while preserving working
lookups. The example agent makes no model calls; only the optimizer does.

Build the task image, check prerequisites, and start the search:

```bash
uv run python benchmarks/smoke/scripts/build_image.py

CONFIG=experiments/smoke-experimenter.yaml
experimenter benchmark check --config "$CONFIG"
RUN_ID=$(experimenter benchmark submit --config "$CONFIG")
experimenter benchmark watch "$RUN_ID"
```

The configuration permits up to two rounds and two new candidates per round.
Allow tens of minutes. `check` verifies inputs and infrastructure without making
model requests. `watch` follows progress; Ctrl+C stops watching while the run continues.

### Inspect the result

```bash
experimenter benchmark evaluations "$RUN_ID" --tasks
experimenter benchmark artifacts "$RUN_ID"
```

Compare the baseline and selected candidate's validation and test scores. The
baseline passes one of three tasks in each split. Use the artifact listing to
find `OPTIMIZATION.md` and the candidate source. A completed run may still select
the unchanged baseline; inspect the scores and changes to establish improvement.
The [Smoke benchmark](benchmarks/smoke/README.md#running-it) explains the tasks
and expected results.

To resume an interrupted run:

```bash
experimenter benchmark resume "$RUN_ID"
experimenter benchmark watch "$RUN_ID"
```

### Alternative: run the loop in your own Codex session

> [!NOTE]
> This is not the standard Experimenter loop above. `experimenter codex` is an
> adaptation of that loop as a Codex skill, for when you have neither OpenShell
> nor optimizer model endpoints. Codex, not code, decides each next step, so a
> run can skip, reorder or cut short a step, and its results may be worse than
> the standard loop's. Use the standard loop for results you report or compare.

A Codex CLI session that you start runs the loop's steps, on your own Codex
login, inside Codex's sandbox. It is a new session for the run, not one you
already have open, so the optimizing agent cannot read the held-out validation
tasks or edit the records it is judged by; the guide explains
[why](docs/experimenter-codex.md#why-a-separate-sandboxed-session). You need the environment from [Install](#install),
Docker, and a Codex login (ChatGPT or API key); the smoke agent needs no model
access.

**Read the [Codex loop guide](docs/experimenter-codex.md) first.** It shows how a
run is organized, what to do when the session stops, how to check the run
afterwards, and how to run the loop on your own agent.

> [!TIP]
> You don't have to run the steps below by hand. Ask a coding agent in this
> checkout, such as a Codex session, to "set up an Experimenter Codex run": it
> follows the `experimenter-codex-setup` skill, runs each command once you agree,
> and leaves you only the Codex login and the two terminals that start the harness
> and the loop.

Build the smoke tasks if you have not run the smoke benchmark above, then check
and prepare a run. `--config` names the loop's settings:
[`benchmarks/smoke/short-run.yaml`](benchmarks/smoke/short-run.yaml) is the smoke
configuration's run config above, so both quick starts run the same short search:

```bash
python benchmarks/smoke/scripts/build_image.py

PROFILE=benchmarks/smoke/optimizer.yaml
RUN_DIR=$HOME/experimenter-runs/codex-smoke    # a new directory
experimenter codex doctor --profile "$PROFILE"
experimenter codex prepare --profile "$PROFILE" --config benchmarks/smoke/short-run.yaml --run-dir "$RUN_DIR"
```

`prepare` prints the remaining steps with the paths filled in. Log Codex in for
this run once, with the command it prints (`CODEX_HOME="$RUN_DIR/codex-home" … login`).

Then use two terminals, each with the environment active and `RUN_DIR` set:

1. Terminal A starts the harness, which runs every evaluation. Leave it running:

   ```bash
   experimenter codex serve --run-dir "$RUN_DIR"
   ```

2. Terminal B opens the Codex session:

   ```bash
   experimenter codex start --run-dir "$RUN_DIR"
   ```

   Inside the Codex session, type `/status` and check that it shows
   `Profile experimenter`. Then type the following to start the loop:

   ```text
   $experimenter-codex
   ```

Allow tens of minutes. If the session shows `Goal blocked (/goal resume)`, type
`/goal resume`. Follow the run from any terminal, and finalize it once the loop
has stopped:

```bash
experimenter codex status --run-dir "$RUN_DIR"
experimenter codex finalize --run-dir "$RUN_DIR"
```

`status` lists each candidate's validation score; `finalize` prints the winner's
source directory and writes `audit.json`.

<a id="related-work"></a>

## 🔗 Related work

Experimenter is related to several lines of work on agent optimization:

- **Prompts and context:** [GEPA](https://arxiv.org/abs/2507.19457) evolves prompts
  through reflection, and [ACE](https://arxiv.org/abs/2510.04618) evolves context playbooks.
- **Agent code:** in [ADAS](https://arxiv.org/abs/2408.08435), a meta-agent programs new
  agents in code, and the [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954)
  evolves agents that modify their own code.
- **Harnesses improved from traces:** [Meta-Harness](https://arxiv.org/abs/2603.28052),
  [AutoSaddler](https://arxiv.org/abs/2608.23041) ([code](https://github.com/microsoft/AutoSaddler)),
  [HarnessFix](https://arxiv.org/abs/2606.06324), and
  [Agentic Harness Engineering](https://arxiv.org/abs/2604.25850).

Other systems that use agents to improve agent harnesses include
[DarwinX](https://github.com/SalesforceAIResearch/Beagle) and
[Harness²](https://github.com/google-research/harness2).

Experimenter applies changes to an existing codebase, separates reference
generation from diagnosis, and links each experiment to its evidence. In line with
[research on overfitting in harness evolution](https://arxiv.org/abs/2607.12227v4),
separate evaluation splits test whether changes generalize, and results are reported
on a test set the search never sees. Multiple search branches preserve alternative
approaches. Edit constraints such as [RRSI](https://arxiv.org/abs/2609.24972v3) would
complement Experimenter's rule that each round's proposals include a minimal fix for
the highest-priority diagnosed failure; a broader change is allowed only as an
additional, bounded alternative.

Guidance from [OpenAI](https://openai.com/index/harness-engineering/),
[Anthropic](https://www.anthropic.com/research/writing-tools-for-agents), and
[LangChain](https://www.langchain.com/blog/better-harness-a-recipe-for-harness-hill-climbing-with-evals)
emphasizes better tools, feedback loops, and rigorous evaluation for reliable agents.
The same applies to the agent doing the optimizing; the
[blog post](https://nvidia-nemo.github.io/Applied-Research/dev-notes/posts/2026-12-08-ten-lessons-from-building-nemo-agent-experimenter/)
describes ten lessons from building Experimenter's own harness.

Experimenter optimizes toward the metric it is given. To find failure patterns in
agent traces and build evaluations that target them, see
[NeMo Compass](https://github.com/NVIDIA-NeMo/nemo-compass) and
[NeMo Eval Author](https://github.com/NVIDIA-NeMo/eval-author), combined in the
[NemoClaw for Agent Optimization blueprint](https://build.nvidia.com/nvidia/nemoclaw-for-agent-optimization/nemoclawcard).

<a id="learn-more"></a>

## 📚 Learn more

- [Ten lessons from building NeMo Agent Experimenter](https://nvidia-nemo.github.io/Applied-Research/dev-notes/posts/2026-12-08-ten-lessons-from-building-nemo-agent-experimenter/): dev-notes blog post.
- [Run a benchmark](docs/run-a-benchmark.md): prepare tasks and submit an experiment.
- [How it works](docs/how-it-works.md): motivation, search loop, and components.
- [Bring your own agent and benchmark](docs/bring-your-own-agent-and-benchmark.md).
- [Configuration](docs/configuration.md).
- [Sandboxing](docs/sandboxing.md).
- [Run the loop in your own Codex session](docs/experimenter-codex.md): without OpenShell or optimizer endpoints.
- [Contributing](CONTRIBUTING.md).

<a id="license"></a>

## 📄 License

The NVIDIA-authored software in this repository is licensed under
[Apache 2.0](LICENSE).

Some benchmark data and integration-test fixtures are third-party material that
keeps its own license: DABstep content under
[CC-BY-4.0](LICENSES/CC-BY-4.0.txt), tau2-bench tasks under
[MIT](LICENSES/MIT.txt), and Terminal-Bench 2.1 tasks and the Harbor DABstep
adapter under Apache 2.0. [NOTICE](NOTICE) lists the sources and licenses, and
[ATTRIBUTION.md](tests/experimenter/fixtures/rationalizer_e2e/ATTRIBUTION.md)
lists each file NVIDIA modified.

Benchmark preparation downloads datasets and other materials from external
sources (see [Run a benchmark](docs/run-a-benchmark.md)). They are not
distributed with this repository:

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not distributed
with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with
all applicable terms, conditions, and licenses, and for verifying the security,
integrity and suitability of any retrieved materials for your specific use case.
This software is provided "AS IS", without warranty of any kind. The author makes
no representations or warranties regarding any retrieved materials, and assumes
no liability for any losses, damages, liabilities or legal consequences from
your use or inability to use this software or any retrieved materials. Use this
software and the retrieved materials at your own risk.**
