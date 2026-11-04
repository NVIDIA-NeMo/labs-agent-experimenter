<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Change the information supplied to the LLM. Covers: `edit_context`, `add_skill`, `edit_skill`, `remove_skill`.

# Lever: Context

## Why pull this lever?

Pull this lever when the information supplied to the LLM is missing, wrong, stale, or
noisy. Use `edit_context` for unconditional knowledge, memory, system prompts, and
context assembly. Use skills for conditional knowledge. Context supplies information;
`prompts` changes how one method reasons with information it already has. A documented
formula or algorithm is still code.

The examples use NOOA where they show framework APIs, but the same principles apply to
equivalent mechanisms in other frameworks.

## Choose the subtype

| Situation | Optimization type |
| --- | --- |
| Unconditional knowledge, a system prompt, memory policy, context source, or injection path is wrong | `edit_context` |
| A distinct reusable knowledge domain is absent | `add_skill` |
| A skill's guidance, trigger, metadata, or registration is wrong | `edit_skill` |
| A skill adds noise, conflicts with better guidance, or is a net negative | `remove_skill` |

## Approach: add or correct reusable guidance

Encode generalizable rules with applicability conditions and contrasting examples.
Check for conflicts with existing rules. Never store benchmark answers, task-specific
library facts, CVEs, or input-specific keyword lists. For `edit_skill`, change the
content, trigger, metadata, or registration needed to make the skill reachable in the
situations it governs; correct guidance that is never selected is not a working skill.

### Positive example: load a reusable policy only where it applies

```markdown
# Patch-location policy

Use this policy only after identifying the failing contract and caller.

| Evidence | Repair |
| --- | --- |
| Shared implementation violates its public contract | Repair the implementation |
| Caller supplies input outside the contract | Repair the caller |
```

Attach the skill through the framework. It is reachable only if the relevant agent gets
it when the trigger matches. A file that is never loaded does nothing.

Use `edit_context` instead for unconditional knowledge, the system prompt, memory policy,
or context injection. Verify that this information reaches every intended call. Keep
task-specific knowledge in a skill so it is loaded only when relevant.

### Negative example: encode an executable formula as guidance

```markdown
# Fee policy

To calculate a fee, multiply the subtotal by 0.029, add 0.30, apply the documented
exemptions, and round using the settlement currency's precision.
```

A skill describes this calculation; it does not run it. Implement it as code. Use
`tools` if the model decides when it applies, otherwise use `topology`.

## Do not pull it when

- One method always needs the judgment rule → `prompts`.
- The rule is a formula, parser, validator, aggregation, transformation, or other
  operation with typed inputs and outputs → choose `tools` or `topology` by who
  controls invocation.
- The agent needs an executable callable capability → `tools`.
- Work needs a separate history, model, tools, or state → `topology` / subagent.

## Evidence of success

The intended information reaches the correct decision, stale or irrelevant information
does not, and the agent uses the information correctly across varied inputs.
