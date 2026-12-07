<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Proposer

The proposer turns failure diagnoses into hypotheses about changes that could improve the agent. Each proposal identifies a surviving candidate to build from and describes the intended change.

## How it works

![Failure diagnoses and search history inform proposals for changes to existing candidates.](../assets/proposer.png)

**Figure 1.** *Failure diagnoses and search history inform proposals for changes to existing candidates.*

The proposer considers the surviving candidates' diagnoses, architectures, and previous experiments. It connects a proposed change to a diagnosed cause and identifies training tasks that could test the intended behavior.

Proposals distinguish the cause of a failure from the proposed remedy. They describe what should change, why it should help, and the expected agent architecture. The builder decides how to implement the proposal in source code.

The proposer consults **optimization cards**: guidance for choosing a change
based on the diagnosed cause. The current cards cover:

- **Prompts:** improve instructions for an existing model-backed reasoning step.
- **Tools:** add or repair operations that the model chooses when to invoke.
- **Topology:** change control flow, reasoning stages, fixed code steps, or agent handoffs.
- **Context:** improve supplied knowledge, memory, system instructions, or conditional skills.
- **Models and configurations:** change model selection, bindings, or runtime settings
  when the evidence points to a model limitation or configuration defect.

The cards and their supported change types are defined in
[cards.py](../../src/experimenter/experimenter/components/cards.py). Developers can
extend this guidance and the corresponding proposal validation when adding a lever.
Across rounds, the search alternates between exploring new approaches and refining promising ones. Previous proposals and their outcomes help avoid repeating unsuccessful ideas.

A proposal can combine insights from several candidates, but it starts from one named ancestor. The combined implementation must be evaluated to establish whether those changes work together.

## Inputs and outputs

The proposer receives diagnoses, candidate architectures, evaluation results, and the search history. It also considers performance objectives, agent constraints, and framework guidance, and can inspect training-task environments. Validation and test task definitions and environments are not provided, although recorded validation results can appear in the history.

The output is a set of proposals within the round's proposal budget. A proposal defines an experiment; its effectiveness is established by building and evaluating the candidate.

## How to customize

The experiment configuration sets the proposal budget. Ethos and framework skills describe agent constraints and relevant framework practices. Further settings are defined in the [implementation](../../src/experimenter/experimenter/components/proposer.py); component replacement is covered in [Write a component](../configuration.md#write-a-component).

## What to inspect

Check that the proposed change addresses the diagnosed cause and that the supporting training tasks exercise it. Compare the intended architecture with the built candidate, then assess its measured results.
