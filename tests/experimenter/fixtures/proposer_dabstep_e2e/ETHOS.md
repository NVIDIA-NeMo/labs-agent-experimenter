<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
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
