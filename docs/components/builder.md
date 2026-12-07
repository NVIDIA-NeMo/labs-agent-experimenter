<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Builder

A builder turns a proposal into a committed agent artifact.

## How it works

![Proposals are implemented in separate source copies, checked on training tasks, and committed as candidates.](../assets/builder.png)

**Figure 1.** *Proposals are implemented in separate source copies, checked on training tasks, and committed as candidates.*

The builder starts from a copy of the candidate named in the proposal. It reads the proposed change, the failure that motivated it, the agent's architecture, and relevant training-task evidence. Each candidate is built independently, so competing proposals can be evaluated separately.

The builder implements a cohesive capability; `max_primary_change_units` optionally limits capabilities and defaults to null.
Changed Python files must pass Ruff lint and candidate-owned pytest tests before promotion; training-task checks guide bounded repairs, and validation measures performance.

Finally, the builder updates the agent documentation and commits the candidate artifact.

## Inputs and outputs

The builder receives:

- the requested change, the diagnosed root cause that prompted it, the training tasks where the failure was observed, and the candidate to build from;
- an editable copy of that candidate's source;
- the Ethos, which describes intended behavior and constraints that changes must respect;
- framework skills and guidance on changes to prompts, tools, agent structure, context, and model settings; and
- relevant training-task instructions, environments, outputs, and execution traces.

The builder can run shell commands and edit files. Changes inside a task environment are temporary and are never copied back to the candidate. Its task interfaces do not expose validation or test tasks, verifier internals, reference answers, or other candidates' source. OpenShell enforces filesystem and network restrictions; see [Sandboxing](../sandboxing.md).

The output is a saved candidate implementation or a build rejection. The proposal and resulting source remain available for comparison.

## How to customize

Agent constraints belong in Ethos and framework-specific instructions in skills. Repair budgets and other builder settings are defined in the [implementation](../../src/experimenter/experimenter/components/coder.py). See [Write a component](../configuration.md#write-a-component) for replacing a component.

## What to inspect

Compare the source change with the proposal and its training-task checks. Then compare validation results with the ancestor's results. An implemented change can still regress on validation.
