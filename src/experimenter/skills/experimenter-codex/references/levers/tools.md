<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Expose or repair a capability that the agent may invoke dynamically while reasoning. Covers: `add_tool`, `edit_tool`, `remove_tool`.

# Lever: Tools

## Why pull this lever?

Pull this lever when behavior can be encoded as code, but should not run every time. A
tool gives the LLM a capability and nudges it to use that capability when relevant. It
can call a shell, browser, database, service, filesystem, or local calculation.

The examples use NOOA where they show framework APIs, but the same principles apply to
equivalent mechanisms in other frameworks.

## Choose the subtype

| Situation | Optimization type |
| --- | --- |
| The agent lacks a callable capability it may need during reasoning | `add_tool` |
| An existing tool has the wrong signature, description, attachment, input, output, permission, scope, retry, or failure contract | `edit_tool` |
| A tool is unused, redundant, misleading, or its result is consistently ignored | `remove_tool` |

## Approach: add an agent-callable capability

An `add_tool` change may add a cohesive collection of tools sharing state and helpers.
Scope the collection to the diagnosed capability.

Give the tool a narrow typed boundary, bounded permissions, and a useful error result.
Attach it where the LLM can call it. Do not wire it as an unconditional Python call;
that belongs under `topology`.

A tool both implements an operation and advertises that operation as an affordance in
the model's action space. The LLM-backed method still chooses whether, when, and with
which arguments to invoke it.

### Positive example: invite schema exploration when relevant

For example, suppose a data explorer writes incorrect joins because it cannot inspect
table relationships. Give it a bounded, read-only SQL capability for discovering schemas
and testing queries; keep the choice of what to inspect and how to join in the LLM-backed
method:

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.agentdoc import doc
from nooa.config import CodeActConfig

class SQLTools:
    def __init__(self, db: Database):
        self.db = db

    def list_tables(self) -> list[str]:
        return self.db.list_tables()

    def describe_table(self, table: str) -> TableSchema:
        return self.db.describe_table(table)

    def run_readonly(self, query: str) -> QueryResult:
        return self.db.run_readonly(query)

class SQLExplorerAgent(Agent):
    def __init__(self, db: Database):
        super().__init__()
        self.sql = SQLTools(db)
        self.context["sql_tool"] = (
            "Inspect this tool when schema exploration is relevant.
{doc(self.sql)}"
        )

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def explore_sql(self, query: str) -> str:
        """Inspect relevant schemas before constructing joins with ``self.sql``."""
        ...
```

The SQL methods are ordinary code. Adding them to the agent lets the model use them when
it needs schema information.

### Negative example: offer a mandatory calculation as an optional tool

Do not expose a calculation as a tool when every execution must use its result:

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.agentdoc import doc
from nooa.config import CodeActConfig

class FeeTools:
    def calculate(self, order: Order) -> Money:
        return calculate_documented_fees(order)

class QuoteAgent(Agent):
    def __init__(self):
        super().__init__()
        self.fees = FeeTools()
        self.context["fee_tool"] = (
            "Inspect this tool when fee rules may apply.
{doc(self.fees)}"
        )

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def quote(self, order: Order) -> Quote:
        """Call ``self.fees.calculate`` before returning the quote."""
        ...
```

Adding `FeeTools` lets the model calculate fees; it does not guarantee the call. Because
every quote needs fees, call it from `topology` instead:

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.config import CodeActConfig

class QuoteAgent(Agent):
    async def quote(self, order: Order) -> Quote:
        fees = calculate_documented_fees(order)
        return await self.explain_quote(order, fees)

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def explain_quote(self, order: Order, fees: Money) -> Quote:
        """Explain the quote using the already-computed authoritative fees."""
        ...
```

Choose by who decides to call it. If the LLM decides from the request, it is a tool,
even for a local calculation. If Python knows when it must run, use `topology`.
An open-ended agentic method is not Python routing: if it must interpret the request to
find the calculation, it should call a tool.

## Approach: repair a tool contract

Use `edit_tool` when the operation is appropriate but the tool is hard to discover or
invoke, or its implementation is wrong. Change its signature, prompt-facing description,
registration, or attachment when those prevent the LLM-backed method from recognizing
and calling it. Also repair truncated inputs, unusable outputs, excessive permissions,
wrong destinations, and failure handling. A correct function that is hidden, ambiguously
described, or not attached at the decision point is still a broken tool affordance.
Preserve best available results instead of exiting on recoverable failures.

For example, an `edit_tool` may both repair the callable and expose its affordance to
the reasoning method:

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.agentdoc import doc
from nooa.config import CodeActConfig

class PaymentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.fee_applicability = FeeApplicabilityTool()
        self.context["fee_tool"] = (
            "Inspect this tool when fee rules may apply.
{doc(self.fee_applicability)}"
        )

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def solve(self, instruction: str) -> str:
        """Use the fee-tool context when its applicability trigger holds."""
        ...
```

The context exposes what can be called and the focused method instruction supplies an
invocation cue. Do not claim this guarantees the call: if Python must guarantee it,
wire a concrete edge under `topology`.

## Approach: remove a harmful capability

Use `remove_tool` when multiple traces show no productive calls, ignored results,
duplicate capability, or misleading output. Remove its registration and any prompt
references so the model is not offered a dead affordance.

## Do not pull it when

- Python can determine exactly when the operation must run and an existing or proposed
  program-controlled path will call it → `topology`.
- The operation is mandatory on every pass through a typed graph edge → `topology`.
- The tool returns the right result but the method misinterprets it → `prompts`.
- The missing item is non-codable reusable guidance → `context`.

## Mechanical defects

Breakage follows the component: repair a broken tool with `edit_tool`. Broken concrete
methods or enforced routing belong to `topology`; binding limits belong to
`models_and_configs`. Mechanical failure is not its own lever.

## Evidence of success

Traces show the tool is available at the intended reasoning steps, invoked only when
relevant, operating within bounded permissions, returning a typed usable result, and
degrading gracefully when its external dependency fails.
