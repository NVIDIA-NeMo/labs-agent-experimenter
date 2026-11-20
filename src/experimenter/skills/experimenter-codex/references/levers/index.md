<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Choose one primary optimization lever from the nearest evidence-backed root cause.

# Optimization Lever Index

An agentic method lets the LLM decide; a concrete method is ordinary Python code.

| Lever | Primary discriminator |
| --- | --- |
| `models_and_configs` | A model limitation or runtime/configuration bug remains. |
| `topology` | The workflow needs a distinct reasoning stage, fixed sequence, typed handoff, or context boundary. |
| `tools` | Code can perform the behavior, but the LLM must choose when to call it. |
| `prompts` | Code cannot encode the needed behavior; an LLM-backed method needs better reasoning. |
| `context` | Unconditional knowledge, memory, system prompts, or conditional skills are missing or wrong. |

## Simple routing policy

Choose a lever, print its card, then choose one of its subtypes. The printed card is not
retained, so print it again if needed. For executable work, compare `tools` and
`topology`: the deciding question is who chooses the call.

Start from the trace evidence and follow this tree:

```text
Is the missing behavior a rule, calculation, validation, or procedure?
├─ Yes → Can it be encoded as reliable code?
│        ├─ Yes → Must it run at a fixed point in the workflow?
│        │        ├─ Yes → topology
│        │        └─ No, the LLM chooses when → tools
│        └─ No → Continue below
└─ No → Continue below

Does the workflow need a distinct reasoning stage, typed handoff, graph change,
fixed sequence, or isolated agent context?
├─ Yes → topology
└─ No → Is unconditional knowledge, memory, a system prompt, or a conditional skill missing or wrong?
         ├─ Yes → context
         └─ No → Does one LLM-backed method have the facts but reason poorly?
                  ├─ Yes → prompts
                  └─ No → Do traces prove a model limitation or runtime/configuration bug?
                           ├─ Yes → models_and_configs
                           └─ No → Recheck the root cause; do not propose a change yet
```

Treat documented formulas, required fields, ordering rules, and output checks as code.
A new LLM-backed stage is still `topology` when the change adds a reasoning phase or
typed handoff. Use `prompts` only when the existing method and workflow are already
correct and that method needs better reasoning.

## Boundary rules

- Prefer code when behavior is fully specified.
- `add_concrete_method` needs a real Python caller. If the LLM decides relevance, use
  `add_tool`.
- `add_tool` may introduce a cohesive collection of tools with independently callable
  operations and shared implementation. The singular subtype name is not a size limit.
- A formula, parser, validator, aggregation, or transformation is code even if it came
  from documentation.
- Use `models_and_configs` only after ruling out the other levers.
- Fix broken tools in `tools`, broken Python calls or graph boundaries in `topology`,
  and broken model bindings or limits in `models_and_configs`.

If no branch fits cleanly, do not propose a change. Otherwise explain the chosen
lever, load its card, choose one compatible subtype, and state the evidence that would
prove the change worked.

## Optimization type → card

The builder reads the card that owns its proposal's `optimization_type`.

| Optimization type | Lever | Card |
| --- | --- | --- |
| `edit_method` | `prompts` | `levers/prompts.md` |
| `make_method_abstract` | `prompts` | `levers/prompts.md` |
| `add_tool` | `tools` | `levers/tools.md` |
| `edit_tool` | `tools` | `levers/tools.md` |
| `remove_tool` | `tools` | `levers/tools.md` |
| `edit_context` | `context` | `levers/context.md` |
| `add_skill` | `context` | `levers/context.md` |
| `edit_skill` | `context` | `levers/context.md` |
| `remove_skill` | `context` | `levers/context.md` |
| `add_concrete_method` | `topology` | `levers/topology.md` |
| `edit_concrete_method` | `topology` | `levers/topology.md` |
| `remove_concrete_method` | `topology` | `levers/topology.md` |
| `make_method_concrete` | `topology` | `levers/topology.md` |
| `add_method` | `topology` | `levers/topology.md` |
| `remove_method` | `topology` | `levers/topology.md` |
| `split_method` | `topology` | `levers/topology.md` |
| `merge_method` | `topology` | `levers/topology.md` |
| `add_subagent` | `topology` | `levers/topology.md` |
| `remove_subagent` | `topology` | `levers/topology.md` |
| `edit_llm` | `models_and_configs` | `levers/models_and_configs.md` |
| `add_llm` | `models_and_configs` | `levers/models_and_configs.md` |
| `remove_llm` | `models_and_configs` | `levers/models_and_configs.md` |
| `edit_config` | `models_and_configs` | `levers/models_and_configs.md` |
