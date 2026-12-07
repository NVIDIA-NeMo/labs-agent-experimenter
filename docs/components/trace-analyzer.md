<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Trace analyzer

The trace analyzer investigates why a candidate failed on training tasks. Its diagnoses guide the next proposals.

## How it works

![Task inputs, execution traces, reference reasoning, and observed outputs provide evidence for diagnosis.](../assets/trace-analyzer.png)

**Figure 1.** *Task inputs, execution traces, reference reasoning, and observed outputs provide evidence for diagnosis.*

The analyzer combines task results, execution traces, and source code to locate a failure and explain its cause. A supporting agent reconstructs a possible solution and checks it in the task environment. Comparing candidates that succeed and fail on the same task can reveal differences worth investigating.

The reconstructed solution can use private tests or references to check what a correct result requires. The reasoning passed to the proposer must describe a solution available from public task inputs, so the proposed repair does not depend on private answers. Reference reasoning can itself contain mistakes.

Each diagnosis connects the expected behavior, observed result, decisive execution step, and likely cause. Failures are grouped when the evidence supports a shared cause that one change could address. Environment and evaluation problems are reported separately from agent failures.

## Inputs and outputs

The analyzer uses the candidate's source, training-task definitions and environments, evaluation results, and traces. It also considers agent constraints, framework skills, and other survivors' training results. Validation and test task definitions and environments are not provided.

The output is a set of diagnoses, groups of related failures, and comparisons between candidates. Missing traces and analysis errors are reported as gaps in evidence.

## How to customize

Framework skills provide domain knowledge, and Ethos describes the behavior the agent must preserve. Useful diagnosis depends on collecting traces that expose the agent's decisions and tool activity. Analysis budgets are defined in the [implementation](../../src/experimenter/experimenter/components/analyzer.py); see [Trace collection](evaluator.md#trace-collection) for integration.

## What to inspect

Follow a diagnosis back to the cited execution steps and source. Check whether the evidence supports the proposed cause and whether grouped failures share it. A plausible explanation still needs an implemented change and independent validation.

Source: [trace analysis](../../src/experimenter/experimenter/components/trace_analyzer.py), [reference reasoning](../../src/experimenter/experimenter/components/rationalizer.py).
