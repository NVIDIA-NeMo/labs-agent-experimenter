<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Evaluator

An outcome evaluator runs a candidate on tasks and measures its performance. The baseline and its descendants use the same evaluation conditions so their results can be compared.

## How it works

The built-in evaluator uses Harbor to run candidates on tasks and collect scores, outputs, and execution traces. It aggregates task scores for training diagnosis and validation selection.

Results are reused when the source, tasks, and evaluation settings match. Changing the judge, model, number of attempts, or other conditions changes the experiment and may require fresh evaluation.

## Execution boundary

The optimizer runs inside OpenShell and requests evaluations from the trusted host. The host runs task agents in Harbor containers and returns results and traces. This keeps task execution separate from the optimizer that edits candidate source. See the architecture diagram in [Sandboxing](../sandboxing.md#execution-boundaries) for the data and execution boundaries.

## Inputs and outputs

An evaluation uses one candidate, a specified task split or subset, and the task environments and verifiers.

The output includes per-task results and aggregate metrics, with outputs and traces available for inspection.

## How to customize

Benchmark contracts define evaluation settings, including attempts, concurrency, model connections, and the agent entry point. For another task harness, see [Bring your own agent and benchmark](../bring-your-own-agent-and-benchmark.md) and the [evaluator implementation](../../src/experimenter/experimenter/components/evaluator/harbor_native.py).

## What to inspect

Compare aggregate scores with per-task results, verifier output, and errors. Check that tasks, models, and evaluation conditions match before comparing candidates. Infrastructure failures and absent traces require different investigation from incorrect answers.

## Trace collection

Agents write OTLP JSONL traces to the directory provided in `TRACE_DIR`. These traces supply the model calls, tool activity, and nested-agent steps used by diagnosis and process scoring.

For example:

```python
trace_dir = Path(os.environ.get("TRACE_DIR", "/workspace/traces"))
```

If a task environment needs a different directory, configure it on the evaluator so the written and collected paths agree:

```yaml
experiment_config:
  outcome_evaluator_config:
    trace_dir: /benchmark/traces
```

Further collection settings are defined in the [evaluator configuration](../../src/experimenter/experimenter/components/evaluator/harbor_native.py).
