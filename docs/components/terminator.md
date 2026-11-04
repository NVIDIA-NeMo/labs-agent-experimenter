<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Terminator

The optional terminator decides whether further search is worthwhile before the round or total candidate limit is reached. It can stop when configured targets are reached or progress appears to have stalled.

## How it works

![Objective targets and progress across rounds determine whether the search continues or proceeds to final selection.](../assets/terminator.svg)

**Figure 1.** *Objective targets and progress across rounds determine whether the search continues or proceeds to final selection.*

At the beginning of a round, the terminator examines candidate measurements and the previous round's analysis. It first checks whether an eligible candidate, including the baseline, satisfies every configured objective target.

For convergence, it compares the Pareto front across a configured window of generations. If the newer front adds no improvement, it reports stagnation. Otherwise, a model can assess the previous analysis for evidence of a plateau, such as repeated diagnoses and unsuccessful changes. These checks require enough search history to assess progress.

Stopping and final selection are separate decisions. The selector still chooses the final candidate from the recorded history. The configured round or total candidate limit bounds the search even when the terminator is disabled.

## Inputs and outputs

The terminator uses candidate scores and generations, objective targets, the convergence window, and previous analysis. It returns a stop or continue decision with a reason.

## How to customize

Objective targets and the convergence window are part of the [experiment configuration](../../src/experimenter/config.py). Targets can stop a run before enough generations have accumulated for a convergence check. The [implementation](../../src/experimenter/experimenter/components/terminator.py) describes the stopping policy.

## What to inspect

Read the stop reason alongside objective values and search history. Distinguish target attainment, lack of progress, and exhaustion of a search limit. A stopped run can return the baseline; stopping does not establish that no better agent exists.
