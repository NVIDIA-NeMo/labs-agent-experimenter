<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimental setup

This page describes the comparisons in the [README results](../README.md#results).
These runs started between October 29 and November 23, 2026, on earlier revisions
of Experimenter, and have not been repeated on the current revision. The committed records
below identify their sources.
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
remain private. It retains its best verified implementation for test evaluation.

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

Experimenter and AutoSaddler use these search limits in the recorded runs:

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
matched for elapsed time or token usage. Exact model, component, and stopping
settings are stored in the linked run records.

## Evaluation

Scores are mean held-out test reward over three attempts per task, displayed as
percentages; errored trials count as zero. GAIA2 includes partial credit. Figure 1
shows, for each method, the mean paired baseline and the mean change across that
method's optimization runs, with equal weight per run.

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
- **GAIA2:** one run per method, paired with one shared baseline. These runs predate
  a harness fix for multi-turn scenarios: follow-up user messages were never
  delivered, so the agent could not progress past the first user turn. This affects
  92 of the 300 test tasks (all 61 adaptability tasks, 30 time tasks and 1 ambiguity
  task). Results measured with the corrected harness are not comparable with these.
  The baseline has the most errored test trials: 143 of 900.
- **Experimenter Skill:** the dashboard also shows an Experimenter Skill run on
  GAIA2. It is not part of Figure 1.

Missing method/benchmark combinations have no bar.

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
| GAIA2 | [Baseline (shared)](../experiments/results/gaia2/20261106T165300Z-gaia2-blog-gaia2-langchain-baseline-8cf415aa/result.json) | 33.69% | — |
| GAIA2 | [Experimenter](../experiments/results/gaia2/20261123T160145Z-gaia2-blog-gaia2-langchain-experimenter-v2-d874783b/result.json) | 33.69% | 42.78% |
| GAIA2 | [AutoSaddler](../experiments/results/gaia2/20261106T173356Z-gaia2-blog-gaia2-langchain-autosaddler-e7efa852/result.json) | 33.69% | 48.15% |
| GAIA2 | [Codex control](../experiments/results/gaia2/20261115T230158Z-gaia2-blog-gaia2-langchain-codex-c1b28c8d/result.json) | 33.69% | 35.80% |

Baselines are test scores of the unchanged agent paired with each run; a dash marks
a baseline-only record.

To reproduce a reported run, use its recorded source revisions and resolved
configuration, including the models, task lists, and budgets. Follow preparation
instructions at those revisions and account for the evaluation differences above.
Matching baseline-agent names do not guarantee identical source revisions.

For new runs, use [Run a benchmark](run-a-benchmark.md) and the current experiment
YAML files. Those files are starting points for new experiments, rather than exact
reproductions of every historical result. The current GAIA2 recipe includes the
multi-turn fix described above, so it does not reproduce the recorded GAIA2
conditions.
