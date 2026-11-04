<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Change model assignments or demonstrated runtime limits after ruling out design defects. Covers: `add_llm`, `edit_llm`, `remove_llm`, `edit_config`.

# Lever: Models and configs

## Why pull this lever?

Pull this lever when traces point to a model limitation or runtime/configuration bug.
Rule out prompts, context, tools, and topology first.

The examples use NOOA where they show framework APIs, but the same principles apply to
equivalent mechanisms in other frameworks.

## Choose the subtype

| Situation | Optimization type |
| --- | --- |
| An existing node needs a stronger, cheaper, or more suitable available model | `edit_llm` |
| A method needs a distinct model while remaining in the same agent context | `add_llm` |
| An LLM binding is unused, redundant, or equivalent to another | `remove_llm` |
| A demonstrated iteration, timeout, size, or retry limit cuts off useful work | `edit_config` |

## Approach: change a model assignment

Use only models in the curated catalog and compare them on the same failing tasks. A
stronger model must fix the failure; a cheaper one must keep accuracy. Change the
binding used by the affected method. Use a `topology` subagent if it also needs its own
context.

### Positive example: strengthen only the demonstrated bottleneck

```yaml
methods:
  propose_change:
    model: azure/openai/gpt-5.5
  summarize_trace:
    model: azure/openai/gpt-5-mini
```

Use a stronger model only for the method whose traces demonstrate a capability failure;
keep cheaper assignments for methods that already meet their contracts.

## Approach: adjust a binding limit

Change the smallest relevant limit and cite the trace or error. Do not raise a limit for
a wrong answer, repeated retries, or the same failure. Change the configuration the
runtime actually reads.

### Negative example: use capacity to mask a design defect

```yaml
context_window: 200000
timeout_seconds: 1800
max_iterations: 100
```

This is the wrong response when traces show a missing fee calculator, an unavailable
tool, a wrong judgment contract, or a broken graph edge. Route the failure to the lever
that owns the defect instead of spending more capacity on the same behavior.

## Do not pull it when

A missing operation, wrong judgment, absent reusable rule, broken capability, or bad
graph boundary explains the failure. Repair that component instead of masking it with
a stronger model or larger limit.

## Evidence of success

The affected tasks complete or the capability failure disappears, prior correct
behavior remains stable, and added cost, latency, or budget is justified by measurable
gain.
