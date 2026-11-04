<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimental setup

This page describes the comparisons in the [README results](../README.md#results).
These runs predate the standalone refactor and have not yet been revalidated on
the refactored implementation. The committed records below identify their sources.
For preparation and commands, follow [Run a benchmark](run-a-benchmark.md).

## Benchmarks and task splits

| Benchmark | Tasks | Baseline agent | Training | Validation | Test |
| --- | --- | --- | ---: | ---: | ---: |
| DABstep | Financial data analysis | LangChain (`dabstep-langchain`) | 10 | 60 | 394 |
| GAIA2 | Interactive assistant tasks | NOOA (`gaia2-nooa`) | 75 | 65 | 300 |
| τ²-bench | Banking scenarios | NOOA (`tau2-nooa`) | 41 | 28 | 28 |
| DiG-bench | Interactive games | NOOA | 9 | 6 | 6 |
| DataSpace | Data analysis | NOOA | 27 | 17 | 16 |

Training tasks provide failure evidence; validation guides candidate selection.
Both are internal to optimization. Test tasks assess the selected agent afterward
and remain excluded from optimization. Each method uses the same task lists for
a given benchmark. DABstep's training tasks also appear in validation; GAIA2 and
τ²-bench use disjoint training and validation sets, as do DiG-bench and DataSpace.

## Compared methods and budgets

**Baseline.** The unchanged agent establishes the starting score for each run.

**Codex control.** A coding agent inspects source and training-task evidence,
implements changes, and requests validation evaluations. Validation task contents
remain private. It retains its best verified implementation for test evaluation.

**Experimenter.** Sub-agents diagnose training failures, propose changes, and
build candidates. Validation guides the evolutionary search and final selection,
which includes the unchanged baseline. See [How it works](how-it-works.md).

**AutoSaddler.** The upstream harness-optimization loop diagnoses execution traces,
updates the agent, and uses validation to select candidates. The records specify
the model and search budget for each run.

Codex uses GPT-5.6 Terra with medium reasoning effort, an eight-hour runtime limit,
and at most 100 interactive evaluation calls; final automatic verification is
additional. The time limit was a practical allowance for a long coding session.
It was not calibrated to match Experimenter's compute budget.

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
Configurations without `candidate_count` retain the time-based behavior above.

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
built-candidate accounting in Gaia's MR 297. Unlike optional evolutionary convergence
termination, Codex must use its full configured candidate count. The different
name distinguishes this requirement from Gaia's `max_candidates` upper limit.

After using the budget, Codex restores its preferred tried source (or the original
baseline) into `agent-1`. Final automatic train and validation verification uses
that selection without consuming candidate slots. A blocked or interrupted run
does not count as a completed candidate-budget run. `runtime_metadata.candidates_tried`
records the completed run's count. This setting applies to the Codex control;
other improvers retain their existing budget settings.

Experimenter uses the optimizer models recorded for each run, with these search limits:

| Setting | DABstep | GAIA2 | τ²-bench | DiG-bench | DataSpace |
| --- | --- | --- | --- | --- | --- |
| Rounds | 15 | 15 | 15 | 15 | 30 |
| Survivors per round | 3 | 3 | 3 | 3 | 2 |
| Candidate proposals per round | 3 + up to 1 consolidation candidate | 5 | 5 | 5 | 2 |
| Training tasks per round (limit) | 10 | 15 | 10 | 9 | 30 |

These are limits, not counts of completed rounds or successful builds. The methods
are not matched for elapsed time or token usage. Exact model, component, and
stopping settings are stored in the linked run records.

## Evaluation

Scores are mean held-out test reward, displayed as percentages. GAIA2 includes
partial credit; DiG-bench reports mean progress rather than task pass rate. The plot
shows each run’s recorded baseline plus the selected agent’s improvement. It reports one optimization
run per method and benchmark, not an average over repeated searches.

The following details matter when interpreting the recorded scores:

- **GAIA2:** 17 errored test tasks were retried for the Experimenter winner,
  producing the reported 41.14% score. Its baseline was not retried.
- **τ²-bench:** the Experimenter baseline was measured later under different
  evaluation conditions from the selected agent. The linked record documents
  the differences.
- **DataSpace AutoSaddler:** the search ended with an error. Candidate `agent-17`
  was selected using validation and tested afterward, scoring 10/16 (62.50%);
  one harness error counts as zero. The 31.25% baseline is reused from the
  linked Experimenter run.
- **τ²-bench AutoSaddler:** final selection retained the baseline, so the gain is zero.

Missing method/benchmark combinations have no bar. Incomplete DABstep and GAIA2
AutoSaddler runs without a selected winner are not included.

## Run records and reproduction

These are the exact records used by the figure. Each includes configuration,
source revisions, task IDs, and candidate evaluations.

| Benchmark | Method / run record | Baseline | Final |
| --- | --- | ---: | ---: |
| DABstep | [Codex](../experiments/results/dabstep/20261001T153753Z-dabstep-langchain-deepseek-codex-e61ecb92/result.json) | 52.79% | 54.82% |
| DABstep | [Experimenter](../experiments/results/dabstep/20261001T085830Z-dabstep-langchain-deepseek-v4-flash-terra-consolidation-fc9b95f9/result.json) | 53.05% | 82.74% |
| GAIA2 | [Codex](../experiments/results/gaia2/20260922T202821Z-gaia2-nooa-deepseek-v4-flash-autosaddler-coding-agent-codex-d211b5a8/result.json) | 28.23% | 28.36% |
| GAIA2 | [Experimenter](../experiments/results/gaia2/20261001T083213Z-gaia2-nooa-experimenter-deepseek-v4-flash-autosaddler-v1-6c44aece/result.json) | 29.34% | 41.14% |
| τ²-bench | [Codex](../experiments/results/tau2-bench/20260915T095221Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-hosted-coding-agent-824960e0/result.json) | 14.29% | 21.43% |
| τ²-bench | [AutoSaddler](../experiments/results/tau2-bench/20260930T210251Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-hosted-autosaddler-26a540a0/result.json) | 21.43% | 21.43% |
| τ²-bench | [Experimenter](../experiments/results/tau2-bench/20260912T105638Z-tau2-banking-knowledge-nooa-deepseek-v4-flash-local-experimenter-0cb90298/result.json) | 25.00% | 35.71% |
| DiG-bench | [AutoSaddler](../experiments/results/digbench/20261001T003332Z-digbench-nooa-deepseek-v4-flash-autosaddler-6a8fe38b/result.json) | 7.92% | 10.30% |
| DiG-bench | [Experimenter](../experiments/results/digbench/20260919T001308Z-digbench-nooa-deepseek-v4-flash-hosted-experimenter-c954fe99/result.json) | 8.63% | 15.77% |
| DataSpace | [AutoSaddler*](../experiments/results/dataspace/20261003T073842Z-dataspace-nooa-qwen3-5-397b-a17b-autosaddler-eaa26f96/result.json) | 31.25% | 62.50% |
| DataSpace | [Experimenter](../experiments/results/dataspace/20260913T174827Z-dataspace-nooa-experimenter-qwen3-5-397b-a17b-v1-4f2afad7/result.json) | 31.25% | 56.25% |

To reproduce a reported run, use its recorded source revisions and resolved
configuration, including the models, task lists, and budgets. Follow preparation
instructions at those revisions and account for the evaluation differences above.
Matching baseline-agent names do not guarantee identical source revisions.

For new runs, use [Run a benchmark](run-a-benchmark.md) and the current experiment
YAML files. Those files are starting points for new experiments, rather than exact
reproductions of every historical result. The current GAIA2 and DataSpace recipes
recreate the public benchmark data, but their maintained baseline agents are not
copies of the registry agents used for the historical results above.
