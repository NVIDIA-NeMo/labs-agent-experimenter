<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Selector

The selector chooses candidates to develop in the next round and the final agent to return. These decisions serve different purposes: preserving promising search directions and selecting a measured result.

## How it works

![Pareto ranking and diversity inform survivor selection; final selection also compares candidates with the baseline.](../assets/selector.png)

**Figure 1.** *Pareto ranking and diversity inform survivor selection; final selection also compares candidates with the baseline.*

The default selector ranks candidates by the configured objectives using Pareto ranking. A candidate dominates another when it is no worse on every objective and better on at least one. Candidates that no other candidate dominates form the first Pareto front; subsequent fronts rank the remaining population.

This retains tradeoffs without choosing a fixed exchange rate between objectives. For example, one candidate may be more accurate while another costs less.

During the search, a model considers candidate architectures, lineage, and analyses alongside Pareto ranking to select diverse survivors. Preserving complementary strengths gives later proposals more approaches to build on.

Final selection considers all recorded candidates with comparable objective measurements, including the unchanged baseline. It excludes measured regressions on protected metrics and computes the remaining Pareto front. Candidates with equal primary objective scores are compared in this order:

1. Highest `aggregate` metric on `validation-trajectory`.
2. Pareto ranking of the configured objective metrics on `train`, respecting maximize/minimize directions.
3. Oldest candidate.

A stage is skipped if any candidate still tied at that stage lacks its required measurements. Individual trajectory rubric scores, unconfigured validation/train metrics, other channels, and reward summaries do not break ties. With the default validation objectives, the priority is **validation → trajectory aggregate → train → oldest**.

The oldest candidate wins remaining ties and tradeoffs, including tradeoffs between primary objectives. This deterministic rule can return the baseline when it remains competitive.

### Final selection flow

```mermaid
flowchart TD
    A[Measured candidates including baseline] --> B[Exclude protected metric regressions]
    B --> C[Primary objective Pareto front]
    C --> D[Group equal primary scores]
    D --> E[Highest trajectory aggregate per group]
    E --> F[Train objective Pareto front for remaining ties]
    F --> G[Choose oldest remaining candidate]
```

## Inputs and outputs

The selector uses measured objectives, regression constraints, and candidate history. During the search it returns a limited set of survivors; at final selection it returns one existing candidate.

Missing objective measurements can prevent selection. Missing protected measurements cannot establish that a candidate preserved the required behavior, so evaluation must provide those measurements.

## How to customize

The experiment defines objectives and metrics that must not regress against the baseline. Optional trajectory scores influence primary ranking when explicitly configured as objectives. Their aggregate breaks equal primary scores during final selection before train objectives are compared. Selection settings and alternative policies are described in the [implementation](../../src/experimenter/experimenter/components/selector.py) and [Write a component](../configuration.md#write-a-component).

## What to inspect

Compare the survivors' scores and complementary strengths. For the final result, inspect the Pareto tradeoffs and protected metrics against the baseline. The final candidate need not be the one with the highest score on a single objective.
