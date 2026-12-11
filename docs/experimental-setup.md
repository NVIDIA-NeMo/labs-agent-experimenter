<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimental setup

This page describes the comparisons in the [README results](../README.md#results).
The committed run records below identify the source revisions, configurations,
and evaluation results used in the figure.
For preparation and commands, follow [Run a benchmark](run-a-benchmark.md).

## Benchmarks and task splits

| Benchmark | Tasks | Baseline agent | Training | Validation | Test |
| --- | --- | --- | ---: | ---: | ---: |
| DABstep | Financial data analysis | LangChain (`dabstep-langchain`) | 10 | 59 | 394 |
| Tau Banking | Banking scenarios | NOOA (`tau-banking-nooa`) | 41 | 28 | 28 |
| GAIA2 | Interactive assistant tasks | LangChain (`gaia2-langchain`) | 75 | 65 | 300 |

The agent under test is DeepSeek V4 Flash in every run. Training tasks provide
failure evidence; validation guides candidate selection. Both are internal to
optimization. Test tasks assess the selected agent afterward and remain excluded
from optimization. Each method uses the same task lists for a given benchmark.
All 10 DABstep training tasks also appear in its validation set; Tau Banking and
GAIA2 use disjoint training and validation sets.

DiG-bench results are preliminary and not part of the README results; see the
DiG-bench tab of the [results dashboard](results-and-dashboards.md).

## Compared methods and budgets

**Baseline.** The unchanged agent establishes the starting score for each run.

**Codex control.** A coding agent inspects source and training-task evidence,
implements changes, and requests validation evaluations. Validation task contents
remain private. It selects a tried implementation using recorded validation feedback, then
verifies the returned source before test evaluation.

**Experimenter.** Sub-agents diagnose training failures, propose changes, and
build candidates. Validation guides the evolutionary search and final selection,
which includes the unchanged baseline. See [How it works](how-it-works.md).

**AutoSaddler.** The upstream harness-optimization loop diagnoses execution traces,
updates the agent, and uses validation to select candidates. In the recorded runs,
its diagnosis and patching use Codex with GPT-5.6 Terra at medium reasoning effort.

The recorded Codex control runs use GPT-5.6 Terra with medium reasoning effort and a
fixed candidate budget: 30 candidates on DABstep and 45 on GAIA2. Tau Banking has
no Codex control run. These budgets were not calibrated to match Experimenter's
compute budget.

For new Codex runs, set `coding_agent.candidate_count` to the exact number of
candidates required for successful completion. `coding_agent.inference_base_url`
is required; there is no default endpoint:

```yaml
coding_agent:
  model: openai/openai/gpt-5.6-terra
  inference_base_url: https://your-model-server/v1
  evaluation_timeout_sec: 57600
  candidate_count: 10
  max_runtime_seconds: null
```

This mode replaces the overall runtime and evaluation-call limits, minimum cycle
count, and reward-gain stopping conditions. Codex must try all ten built
candidates before selecting its preferred candidate; reaching a reward target
does not end the search early. Each evaluation still has its configured timeout.
Configurations without `candidate_count` use the time-based mode instead, limited by
`max_runtime_seconds` and `max_evaluations`.

A candidate slot counts a successfully built candidate submitted for evaluation,
excluding the baseline and failed local builds. Use `evaluate validation --candidate c1
--name c1-validation` and reuse `c1` for train or retries of that same source. A new
identity counts separately even if its source is identical. Changing source requires
a new identity. Python compilation, archive and submission-validation failures do
not consume slots; evaluation failures after a valid submission do. Without an
explicit identity, identical source reuses its existing slot for compatibility.

Snapshots are saved under `coding-agent-candidates/candidate-NNNN/agent-1`, with
identity metadata in the adjacent `candidate.json`. Earlier attempts remain intact.
`candidate_count: 0` permits baseline-only selection. Candidate and runtime budgets
are mutually exclusive; set the unused runtime budget to null. This follows the
loop's built-candidate accounting. Unlike optional evolutionary convergence
termination, Codex must use its full configured candidate count. The different
name distinguishes this requirement from the `max_candidates` upper limit.

After using the budget, Codex restores its preferred tried source (or the original
baseline) into `agent-1`. Final automatic train and validation verification uses
that selection without consuming candidate slots. A blocked or interrupted run
does not count as a completed candidate-budget run. `runtime_metadata.candidates_tried`
records the completed run's count. This setting applies to the Codex control;
other improvers retain their existing budget settings.

Experimenter and AutoSaddler use these search limits and held-out evaluation
settings:

| Setting | DABstep | Tau Banking | GAIA2 |
| --- | ---: | ---: | ---: |
| Candidates (limit) | 30 | 30 | 45 |
| Candidate proposals per round | 3 | 3 | 3 |
| Survivors per round | 3 | 3 | 3 |
| Training tasks per round (limit) | 10 | 15 | 15 |
| Evaluation attempts per task | 3 | 3 | 3 |

There is no limit on rounds. These are limits, not counts of completed rounds or
successful builds. Experimenter uses GPT-5.6 Terra as its default optimizer model and
GPT-5.6 Luna for trajectory scoring and convergence checks. The methods are not
matched for elapsed time, optimizer compute, or inference token usage. Exact
model, component, and stopping settings are stored in the linked run records.

## Evaluation

Scores are mean held-out test reward over three attempts per task, displayed as
percentages. GAIA2 includes partial credit; measured rewards are retained even
when execution times out. Missing rewards contribute zero. Figure 1 shows the
mean paired baseline and mean change across optimization runs, with equal
weight per run.

The following details matter when interpreting the recorded scores:

- **DABstep:** three runs per method, all paired with one shared three-attempt
  baseline. The first Experimenter and AutoSaddler runs used an earlier Experimenter
  revision than their repeats. The first Experimenter run also had no candidate
  limit and did not set the agent's reasoning effort to high, unlike the repeats.
- **Tau Banking:** one Experimenter run and three AutoSaddler runs, each paired with
  its own baseline: 25.00% (21/84), 30.95% (26/84) and 20.24% (17/84). AutoSaddler
  runs 2 and 3 reuse the same 17/84 evaluation. Task IDs and model settings match,
  but dataset digests and endpoint-handling code differ, so these baseline
  differences cannot be attributed to variance alone.
- **GAIA2:** one optimization run per method with a 45-candidate budget. All
  methods share the initial agent, task splits, task and judge model settings,
  external task limits, validation baseline, and three-attempt held-out baseline.
  The reruns use the corrected multi-turn benchmark harness; pre-fix results are
  excluded. The methods ran on small-fix revisions, listed below.

AutoSaddler used its full 45-candidate budget. Of the 45 built candidates, 24
passed its training acceptance gate and received full validation; the other 21
were rejected before full validation. Its exported history contains those 24
candidates and the baseline, so the shorter history does not indicate early
termination.

The Codex control returned one agent. It scored 42.94% on validation, below the
45.49% baseline, and 44.84% on the held-out test set, against 45.20% for the
baseline.

Missing method/benchmark combinations have no bar.

## Source revisions and configurations

The methods ran on small-fix revisions of Experimenter (resuming, baseline reuse,
builder repair attempts). They are pushed for reproducibility and linked below with
each method's blog configuration. The records retain the resolved settings actually
used for each run.

| Method | Launch commit | Blog configuration |
| --- | --- | --- |
| Experimenter | [`2c833f1`](https://github.com/NVIDIA-NeMo/labs-agent-experimenter/commit/2c833f110ab192df30523dc2236c0b5254db9ac2) | [Experimenter v2](../experiments/blog/gaia2-langchain-experimenter-v2.yaml) |
| AutoSaddler | [`0244e56`](https://github.com/NVIDIA-NeMo/labs-agent-experimenter/commit/0244e568e1b18a392225ed544aa2a5b4e15618c8) | [AutoSaddler](../experiments/blog/gaia2-langchain-autosaddler.yaml) |
| Codex | [`306a404`](https://github.com/NVIDIA-NeMo/labs-agent-experimenter/commit/306a404fe1926ee698020047e9206085aacb7759) | [Codex](../experiments/blog/gaia2-langchain-codex.yaml) |

AutoSaddler's final continuation used concurrency 65. The original launches
specified one held-out attempt; two additional evaluations per method used the
frozen final agents.

## Run records and reproduction

These are the exact records used by the figure. Each includes configuration,
source revisions, task IDs, and candidate evaluations.

| Benchmark | Method / run record | Baseline | Final |
| --- | --- | ---: | ---: |
| DABstep | [Baseline (shared)](../experiments/results/dabstep/20261030T110629Z-dabstep-blog-dabstep-langchain-baseline-5523354d/result.json) | 54.65% | — |
| DABstep | [Experimenter, run 1](../experiments/results/dabstep/20261113T152541Z-dabstep-blog-dabstep-langchain-experimenter-graph-proposer-full-run-5de7f684/result.json) | 54.65% | 78.85% |
| DABstep | [Experimenter, run 2](../experiments/results/dabstep/20261116T163226Z-dabstep-blog-dabstep-langchain-experimenter-graph-proposer-repeat-2-4b250497/result.json) | 54.65% | 74.62% |
| DABstep | [Experimenter, run 3](../experiments/results/dabstep/20261118T093244Z-dabstep-blog-dabstep-langchain-experimenter-graph-proposer-repeat-2-queued-1-654fbfba/result.json) | 54.65% | 71.40% |
| DABstep | [AutoSaddler, run 1](../experiments/results/dabstep/20261106T085400Z-dabstep-blog-dabstep-langchain-autosaddler-cfbbe7c0/result.json) | 54.65% | 64.47% |
| DABstep | [AutoSaddler, run 2](../experiments/results/dabstep/20261108T214422Z-dabstep-blog-dabstep-langchain-autosaddler-repl-2-68610fb5/result.json) | 54.65% | 60.49% |
| DABstep | [AutoSaddler, run 3](../experiments/results/dabstep/20261109T140133Z-dabstep-blog-dabstep-langchain-autosaddler-repl-1-567665d1/result.json) | 54.65% | 70.90% |
| DABstep | [Codex control, run 1](../experiments/results/dabstep/20261111T091945Z-dabstep-blog-dabstep-langchain-codex-repl-3-a65b488c/result.json) | 54.65% | 60.74% |
| DABstep | [Codex control, run 2](../experiments/results/dabstep/20261111T103432Z-dabstep-blog-dabstep-langchain-codex-repl-2-a07fd4f9/result.json) | 54.65% | 55.84% |
| DABstep | [Codex control, run 3](../experiments/results/dabstep/20261112T110914Z-dabstep-blog-dabstep-langchain-codex-repl-5-eaef2884/result.json) | 54.65% | 56.01% |
| Tau Banking | [Baseline (AutoSaddler runs 2 and 3)](../experiments/results/tau-banking/20261110T164021Z-tau-banking-blog-tau-banking-nooa-baseline-daa0cef8/result.json) | 20.24% | — |
| Tau Banking | [Experimenter](../experiments/results/tau-banking/20261030T091808Z-tau-banking-blog-tau-banking-nooa-experimenter-d325ad76/result.json) | 25.00% | 35.71% |
| Tau Banking | [AutoSaddler, run 1](../experiments/results/tau-banking/20261103T105217Z-tau-banking-blog-tau-banking-nooa-autosaddler-5a092706/result.json) | 30.95% | 20.24% |
| Tau Banking | [AutoSaddler, run 2](../experiments/results/tau-banking/20261110T184413Z-tau-banking-blog-tau-banking-nooa-autosaddler-359bb860/result.json) | 20.24% | 29.76% |
| Tau Banking | [AutoSaddler, run 3](../experiments/results/tau-banking/20261118T130341Z-tau-banking-blog-tau-banking-nooa-autosaddler-509ccf0a/result.json) | 20.24% | 36.90% |
| GAIA2 | [Experimenter](../experiments/results/gaia2/20261205T175747Z-gaia2-blog-gaia2-langchain-experimenter-v2-turn-fix-1eb59024/result.json) | 45.20% | 64.60% |
| GAIA2 | [AutoSaddler](../experiments/results/gaia2/20261209T084517Z-gaia2-blog-gaia2-langchain-autosaddler-shared-validation-f1c0da76/result.json) | 45.20% | 52.28% |
| GAIA2 | [Codex control](../experiments/results/gaia2/20261208T165431Z-gaia2-blog-gaia2-langchain-codex-turn-fix-55a10d18/result.json) | 45.20% | 44.84% |

Baselines are test scores of the unchanged agent paired with each run; a dash marks
a baseline-only record.

`finished_at` records the final included held-out evaluation's completion.
`benchmark_exit_code` refers to the original benchmark launcher: 0 for
Experimenter and Codex, and `null` for AutoSaddler because its detached launcher
did not capture a numeric exit code. AutoSaddler's original launch failed during
provider cleanup; its frozen winner was evaluated afterward without restarting
the optimization.

To reproduce a reported run, use its recorded source revisions and resolved
configuration, including the models, task lists, and budgets. Follow preparation
instructions at those revisions and account for the evaluation differences above.
Matching baseline-agent names do not guarantee identical source revisions.

For new runs, use [Run a benchmark](run-a-benchmark.md) and the current experiment
YAML files. Those files are starting points for new experiments, rather than exact
reproductions of every historical result.
