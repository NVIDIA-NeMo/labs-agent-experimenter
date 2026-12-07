<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Trajectory scorer

The optional trajectory scorer assesses progress visible in execution traces that a final task score may miss. For example, two candidates may both fail a task even though one gathers the necessary information and fails only at the final step.

## How it works

The scorer turns task requirements into a weighted goal tree, assesses validation traces against its leaf criteria, and combines those assessments into a process score. Diagnoses from later rounds can refine the criteria. The example below follows one such revision from a Terminal Bench run.

![A goal tree defines intermediate capabilities; trace evidence supports scores that are combined by weight.](../assets/trajectory-scorer.png)

**Figure 1.** *Green circles inside the candidate boxes represent trace spans; purple lines connect cited spans to assessments. Scores are averaged across tasks for each criterion, then combined using criterion weights.*

**Define the criteria.** Training-task requirements, agent constraints, framework skills, and recent diagnoses inform the goal tree. Each leaf defines behavior to look for in a trace. Sibling weights sum to one; a leaf's effective weight is the product of the weights along its path from the root.

> **Example — the tree before revision.** The first scoring batch used this tree (labels shortened):
>
> ```text
> Complete the task
> ├─ Inspect and implement                 0.55
> └─ Validate the result                   0.45
>    └─ Pass all required tests            1.00
> ```
>
> The test criterion was defined as: “Run and pass every requested non-excluded test, investigating and repairing any failure before declaring the task complete.” Its effective weight was `0.45 × 1.00 = 0.45`.

**Use diagnoses to refine the tree.** A diagnosis can identify a requirement that the existing criteria do not explicitly assess. The scorer adds a criterion and adjusts the weights to make room for it.

> **The gap.** In a training task, the agent's completion audit accepted a result despite one failing test and the wrong NumPy version. Passing every test was already required by the tree; checking the required dependency version was not explicit in that leaf.
>
> **The revision.** The next tree added `machine-check-acceptance-criteria`, defined as: “Machine-check every explicit acceptance criterion, including required versions, command exit status, exclusions, and direct artifact or output bytes, and reject completion when any required check is unmet.”
>
> ```text
> Complete the task
> ├─ Inspect and implement                 0.55
> └─ Validate the result                   0.45
>    ├─ Pass all required tests            0.60 → 0.27 overall
>    └─ Machine-check acceptance criteria  0.40 → 0.18 overall
> ```
>
> This makes checking all acceptance requirements an explicit scoring dimension alongside passing tests.

**Assess trace evidence.** The scorer compares candidate traces against each leaf criterion and records a score with an explanation. When its budget limits the tasks it can inspect, it prioritizes ties on the configured outcome objectives, starting with the worst results. For task success, shared failures take priority over shared successes.

> **Apply the new criterion.** The same `agent-1` validation trace for `build-pmars` was assessed under both trees. This task required building a program, checking its output, and verifying that it worked without X11 dependencies.
>
> | Criterion | Before revision | After revision |
> | --- | ---: | ---: |
> | Inspect and implement | 0.96 | 0.96 |
> | Pass all required tests | 0.95 | 0.97 |
> | Machine-check acceptance criteria | — | 0.94 |
>
> The new criterion's explanation cited the exact output `Results: 12 30 8`, dependency inspection showing no X11 libraries, and the debugger prompt. It also noted malformed structured responses before the evidence was recorded successfully.
>
> These are model judgments about an unchanged trace, not evidence that the agent improved between assessments. The new criterion exposes an additional dimension of its behavior; rescoring and changes in peer candidates can also change existing scores.

**Combine the scores.** Weights belong to criteria, not tasks. For each leaf, the scorer averages the scores across assessed tasks, then sums these means multiplied by the leaf's effective weight.

> **Calculate the process score.** Under the revised tree, `agent-1` was assessed on three validation tasks: building pMARS, repairing a Git repository, and editing text. Its criterion means were:
>
> | Criterion | Mean score | Effective weight |
> | --- | ---: | ---: |
> | Inspect and implement | 0.9267 | 0.55 |
> | Pass all required tests | 0.9367 | 0.27 |
> | Machine-check acceptance criteria | 0.9300 | 0.18 |
>
> Using the rounded means, the calculation is `0.55 × 0.9267 + 0.27 × 0.9367 + 0.18 × 0.9300 ≈ 0.9300`. This is a process score, not a task success rate.

The output retains individual scores and explanations alongside the aggregate. Comparison requires usable traces from at least two candidates on the same task; missing traces or an invalid goal tree can leave candidates without a process score.

## How to customize

Process scoring is useful when task rewards provide too little feedback to distinguish partial progress. It involves model judgment and adds evaluation cost; a high process score does not establish task correctness. It affects primary ranking when explicitly included in the experiment's objectives. During final selection, its aggregate breaks equal primary scores before train objectives are compared. The [implementation](../../src/experimenter/experimenter/components/trace_scorer.py) and [goal-tree definition](../../src/experimenter/experimenter/components/goal_tree.py) describe the available settings.

## What to inspect

Check that each criterion applies to the tasks being scored, then follow the evidence supporting its scores. A task-specific criterion can penalize unrelated tasks: later in this run, a Vim-macro criterion gave a Git-repair trace a low score because it contained no macros.

When comparing scores, check the goal-tree version, assessed tasks, and peer candidates. A score change can reflect a different rubric or comparison group rather than different agent behavior.
