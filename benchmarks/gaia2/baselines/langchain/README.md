<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GAIA2 LangChain baseline

This is the LangChain baseline agent we use for GAIA2. Its specification is
[ETHOS.md](ETHOS.md). The tools, system prompt, MCP interaction, recursion limit,
trace exporter, and dependency lock are preserved. The local wrapper forwards
the evaluator's explicit model/environment, and the model honors
`AUT_REASONING_EFFORT` when supplied.

This baseline shares the repository-owned GAIA2 preparation recipe and tasks
([../../README.md](../../README.md)). Contracts in `experiments/blog/` select it with
`benchmark_path: ../../benchmarks/gaia2` and `baselines: [gaia2-langchain]`.
[../../baseline.yaml](../../baseline.yaml) selects this source directory, its
ETHOS, and LangChain framework guidance. The NOOA agent in `../../agent/` remains
the default local source.
