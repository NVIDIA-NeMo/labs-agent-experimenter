<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Builder

A builder turns a proposal into a committed agent artifact.

## How it works

![Proposals are implemented in separate source copies, checked on training tasks, and committed as candidates.](../assets/builder.svg)

**Figure 1.** *Proposals are implemented in separate source copies, checked on training tasks, and committed as candidates.*

The builder starts from a copy of the candidate named in the proposal. It reads the proposed change, the failure that motivated it, the agent's architecture, and relevant training-task evidence. Each candidate is built independently, so competing proposals can be evaluated separately.

The builder implements a cohesive capability, including supporting modules, methods, tests, wiring, and agent-facing text. The optional `max_primary_change_units` limit counts capabilities, not individual functions or files; its default is null.

Changed Python files must pass Ruff formatting at 120 columns, E4/E7/E9/F lint checks, and focused pytest tests in `candidate_tests/`. Tests use synthetic fixtures and run in the candidate's locked uv environment. These are candidate-owned tests; protected benchmark verifier tests remain inaccessible. Definite quality failures block promotion after the bounded repair budget. Ruff is installed with the optimizer; pytest is supplied through `uv run --with pytest==9.1.1` without editing the candidate's dependency lock.

The runtime image includes `uv`. The OpenShell policies permit only that executable
to download dependencies over HTTPS from `pypi.org`, `files.pythonhosted.org`,
`github.com`, and `codeload.github.com`. This supports the locked test environment
without granting other programs general package-host access.

The builder also checks the modified agent on relevant training tasks. If a check exposes a defect, it tries to repair it within the configured budget. An inconclusive task-shell check can still allow a candidate through to validation after its code-quality checks pass. Validation measures whether the implementation improves performance.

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
