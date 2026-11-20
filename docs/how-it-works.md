<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# How it works

Experimenter performs diagnosis-guided evolutionary search over an existing
agent's source code and configuration. This guide explains how failures on training tasks lead to
proposed changes, how evaluation guides the search, and how the final agent is
selected. We call the agent being optimized the **agent under test (AUT)**.

For installation and a first run, use the [Quick start](../README.md#quick-start).

## Define what improvement means

We start with an existing baseline agent, $\mathrm{agent}_0$, and separate training,
validation, and held-out test sets. Training tasks help explain failures and
suggest changes. Validation tasks guide selection during the search. Test tasks
measure the selected agent's performance afterward to assess generalization;
test results do not guide optimization.

Objectives specify metrics to maximize or minimize, such as task success, cost,
or both. Regression constraints specify behavior that must be preserved. Every
candidate is measured under the same evaluation conditions.

The default selector uses Pareto ranking: one candidate dominates another when
it is at least as good on every objective and better on at least one. When one
candidate is more accurate and another costs less, both may remain worth exploring.
This preserves tradeoffs without assigning a fixed exchange rate between metrics.

## Organize the search into rounds

The search starts by measuring the unchanged baseline $\mathrm{agent}_0$
(recorded as `agent-0`) on validation tasks. The experiment configuration limits
the number of rounds $T$, the candidates kept for further work $K$, and the new
candidate proposals per round $B$. Each proposal can produce a new candidate;
failed builds may leave fewer than $B$ new candidates to evaluate.

Each round selects survivors, runs training tasks, diagnoses failures, proposes
changes, builds candidates, and measures them on validation. Candidate builds and
evaluations can run in parallel. Validation scores feed the next round's selection.

An evolution tree records candidate lineage, scores, analyses, and proposals.
Each candidate is represented by a node:

$$
\mathrm{node}_i = (\mathrm{candidate}_i, \mathrm{analysis}_i, \mathrm{metadata}_i).
$$

Each node stores a candidate implementation, its failure analysis, and metadata.
An edge connects it to the earlier candidate it was built from.
Previous attempts remain available as evidence and for final selection. New
proposals branch from current survivors, each naming the ancestor whose source
will be copied. A proposal, its implementation, and its measured results are
recorded separately.

![Initialize the baseline, then select survivors, evaluate on training tasks, diagnose failures, propose changes, build candidates, and evaluate on validation.](assets/method.svg)

**Figure 1.** *Each round selects survivors, diagnoses training failures, and builds proposed
improvements. Validation results guide the next round; final selection includes
the unchanged baseline.*

The six numbered steps below follow the figure.

**1. Select survivors: Choose which candidates to develop further.** The [Selector](components/selector.md) combines Pareto ranking with a model's assessment of
architectures and history to retain diverse survivors. Diversity preserves
strengths a single highest score might overlook. These survivors are the parents
from which this round's proposals can build new candidates. In the first round,
the unchanged baseline is the only candidate.

**2. Evaluate on train: Find failures on training tasks.** The [Evaluator](components/evaluator.md) runs survivors on training tasks and scores their
answers against task criteria. To reduce cost, each round can use a randomly
sampled batch. All survivors receive the same batch within a round; small
datasets can be evaluated in full.

The output includes aggregate and per-task scores, execution traces, and task
artifacts. Traces capture model calls, tool activity, and errors, providing the
evidence needed to explain a failure.

**3. Diagnose: Understand why the agent failed.** The [Trace analyzer](components/trace-analyzer.md) investigates failures using training
results, traces, source code, and the agent's intended behavior. Comparing
candidates that handled a task differently helps connect failures to decisions
or code that may have caused them.

A supporting subagent works out a possible solution and checks it in the task
environment. It may consult private tests or references while debugging, but the
returned reasoning must describe steps available from public task inputs. This
reference helps identify missing or incorrect steps; it can itself contain mistakes.

The output is evidence-backed diagnoses. Failures with a shared cause are grouped
so one change may address several tasks. Environment and evaluation problems are
reported separately, as are missing traces and other gaps in evidence.

**4. Propose: Turn diagnoses into hypotheses.** The [Proposer](components/proposer.md) uses diagnoses and earlier attempts to choose what to
change next. Each proposal names a surviving ancestor and connects a focused
change to an observed failure. It explains the change, why it should help, and
which training tasks could test it.

Changes can affect prompts, tools, skills, context, control flow, or model and
runtime configuration. Optimization cards guide which kind of change may help.
Across rounds, guidance alternates between exploring new approaches and refining
promising ones. Previous attempts help avoid repeating unsuccessful ideas.

A proposal can combine ideas from different candidates, but the builder starts
from one named ancestor. The combined candidate must be evaluated to establish
whether those changes work together. Focused interventions make improvements
and regressions easier to attribute.

**5. Build: Implement and test each hypothesis.** The [Builder](components/builder.md) receives a proposal and its ancestor. It creates an
independent source copy, implements the change, and checks it on relevant
training tasks. If those checks expose a defect, it tries to repair it within
the configured round or total built-candidate budget.

The result is a candidate or a build rejection. Changed Python code must pass
formatting, lint, and candidate-owned unit tests before promotion. Inconclusive
task-shell checks can still allow a candidate through after those quality checks
pass, making validation essential. A successful build is not a claim that
performance improved.

**6. Evaluate on validation: Measure how well candidates generalize.** The [Evaluator](components/evaluator.md) measures new candidates on validation tasks under
the same evaluation conditions as the starting agent. The survivors and new
candidates form the pool for the next round: their validation scores guide
which candidates to develop further in step 1.

Because validation guides search repeatedly, it can also be overfit. A separate
test set is needed to assess how well the final result generalizes.

**Optional: look for progress that task scores miss.** The optional [Trajectory scorer](components/trajectory-scorer.md) provides feedback when a
final task score hides useful progress. It breaks capabilities needed by training
tasks into smaller goals, then examines validation traces for evidence that
candidates achieved them. Goal scores are combined using weights that express
their relative importance.

For example, two agents may both fail a task even though one gathered the right
information and failed only at the final step. Process feedback can help recognize
that difference. These scores affect selection only when configured as objectives.
They add evaluation cost and can be mistaken; missing traces can prevent scoring.

## Stop the search and select a winner

The search ends at the round limit or when no proposals remain. When enabled,
the [Terminator](components/terminator.md) can stop early when a candidate reaches the
configured targets or the search appears to have stalled. It checks measured
progress and may use the previous round's analysis to judge whether another
round is worthwhile.

Final selection considers all recorded candidates with the required objective
measurements, including the unchanged starting agent. Candidates with measured
regressions on protected metrics are excluded. A run may, for example, minimize
cost while requiring accuracy to remain at least as high as the baseline.
Missing protected measurements are skipped, so preservation claims require
those metrics to be measured.

The default selector removes candidates dominated across the objectives, then
chooses the oldest among those left. This resolves equal scores and different
tradeoffs reproducibly. The baseline can win; missing required objective
measurements can leave no winner.

Saved source changes, results, and diagnoses explain the decision. Held-out test
evaluation then assesses how well the selected agent generalizes.

## Guides and next steps

- [Quick start](../README.md#quick-start): run the smoke agent.
- [Bring your own agent and benchmark](bring-your-own-agent-and-benchmark.md): source, tasks, scoring, and a first run.
- [Search strategies](components/search-strategies.md): budgets, sampling, resume, and other strategies.
- [Sandboxing](sandboxing.md): OpenShell setup and task-evaluation boundaries.
- [Experimental setup](experimental-setup.md): benchmarks, evaluation protocol, and reproduction.
- [Run a benchmark](run-a-benchmark.md): prepare, launch, inspect, and resume.
- [Contributing](../CONTRIBUTING.md): development setup and checks.
