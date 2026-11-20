<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DABstep agent

## Workspace overview

DABStep (Data Agent Benchmark for Multi-Step Reasoning) evaluates an agent's
ability to investigate synthetic payment-processing data through filesystem
exploration and reproducible analysis. Work in the isolated task container. The
shared corpus is mounted at `/workdir/data/` and contains payment records
(`payments.csv`), fee configuration (`fees.json`), merchant data
(`merchant_data.json`), MCC and acquirer-country reference tables, and the
payment-system documentation (`manual.md` and `payments-readme.md`).

Treat the documentation as the source of truth for field meanings, fee rules,
and calculation conventions. Use local shell, search, and file-editing tools to
explore the corpus and write small, reproducible Python or shell analyses;
pandas is available. The data is synthetic and no real financial systems are in
scope. Do not inspect, modify, or run anything under `/tests`.

## Tool integration

Add new tools and cohesive collections of tools to the persistent Python REPL
provided by `execute_python`. Implement them as ordinary Python functions or
objects, and bind them into the `namespace` passed to `_execute_python_tool` in
`DABstepAgent.solve`. For example, expose a shared tool collection as
`namespace["analysis_tools"] = AnalysisTools(...)`, with its public methods
callable from Python analysis code.

Create shared tool instances once per solve so their state and cached data remain
available across successive `execute_python` calls. Return useful Python values,
including pandas objects when appropriate, so callers can compose tool results
with further analysis in the same REPL. Keep the existing `pd` and `shell`
bindings available.

Describe the exposed names and their intended use in the agent's prompt and tool
documentation. Additional LangChain tool registrations are allowed, but every
new analysis tool must also be available through the Python REPL. Verify that
the agent can call the exposed methods and reuse their state across separate
`execute_python` calls, using candidate-owned tests with synthetic inputs.

## Tasks

Each task is a financial-data factoid question about the shared corpus.
Questions may require filtering and aggregating transaction records, looking up
merchant or MCC metadata, applying fee rules, comparing payment options, or
calculating a fee from the documented formula. They range from direct lookups
and simple aggregations to multi-step analyses that combine several sources.
Follow every task-specific condition, tie-break rule, rounding requirement, and
required response format. If the requested result is not applicable, return
`Not Applicable` when the task directs you to do so.

## Deliverable

Write the computed final answer, and only that answer, to
`/workdir/answer.txt`. The task instruction is authoritative for the exact
output format; do not add explanation or other files as part of the deliverable.
Evaluation is deterministic and answer-based, so a correct calculation must
also be rendered exactly in the requested format.
