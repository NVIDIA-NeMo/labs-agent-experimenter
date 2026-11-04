<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Fix how one existing LLM-backed agentic method judges its inputs when its facts and graph are already correct. Covers: `edit_method`, `make_method_abstract`.

# Lever: Prompts

## Why pull this lever?

Pull this lever when the needed behavior cannot be encoded as code and an LLM-backed
method needs better reasoning. Use it when the method has the right facts but reaches
the wrong conclusion. If code can do the work, use `topology` or `tools` instead.

The examples use NOOA where they show framework APIs, but the same principles apply to
equivalent mechanisms in other frameworks. In NOOA, the `@strategy` method docstring is
the method prompt; place the instruction on the equivalent LLM-backed method elsewhere.

## Choose the subtype

| Situation | Optimization type |
| --- | --- |
| An existing LLM-backed agentic method has the wrong judgment, signature, inputs, output contract, or method-local instructions | `edit_method` |
| Concrete heuristics fail because the operation genuinely requires contextual judgment | `make_method_abstract` |

## Approach: edit one method's judgment contract

Name the exact logical error visible in traces. Require the missing intermediate
judgment explicitly, and return a typed result that downstream code can consume.
Change the signature and update its existing callers when necessary so the method
actually receives the evidence required by the repaired judgment. Do not add generic
instructions such as "reason carefully," or invent a new graph node under this subtype.

### Positive example: repair a contextual judgment

Root cause: the agent conflates the implementation behavior with the test expectation.

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.config import CodeActConfig
from pydantic import BaseModel

class BugLocation(BaseModel):
    symbol: str
    evidence: list[str]
    expectation_is_wrong: bool

class SWEAgent(Agent):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def locate_bug(self, issue: str, test_results: dict) -> BugLocation:
        """Locate the bug in production code.

        Judge implementation behavior separately from the test expectation. Return the
        production symbol and evidence before deciding whether the expectation is wrong.
        """
        ...
```

Use this when traces show the method has the needed facts but repeatedly makes the same
wrong inference.

### Negative example: prompting for deterministic repository preparation

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.agentdoc import doc
from nooa.config import CodeActConfig

class SWEAgent(Agent):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def explore_repository(self, issue: str) -> RepositoryContext:
        """Read README.md and list repository files before investigating."""
        ...
```

Reading a known file and listing a directory are code. If every investigation needs
them, run them on a program-controlled path:

```python
from pathlib import Path

class SWEAgent(Agent):
    def repository_context(self, root: Path) -> RepositoryContext:
        return RepositoryContext(
            readme=(root / "README.md").read_text(),
            files=sorted(str(path.relative_to(root)) for path in root.rglob("*")),
        )

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def explore_repository(self, issue: str) -> RepositoryContext:
        """Investigate the issue using the guaranteed repository context."""
        context = self.repository_context(self.workspace)
        ...
```

## Approach: convert brittle code into judgment

Use `make_method_abstract` only when a concrete heuristic fails on ambiguous input.
Replace it with an LLM-backed method at the same call site and give it a typed result.
Keep parsing, exact filtering, calculation, validation, and formatting as code.

For example, a title cannot always be derived correctly by taking the first line. If
traces show that selecting a title genuinely requires understanding the input, replace
the brittle concrete heuristic with an LLM-backed agentic method and a specific output contract:

```python
from nooa import Agent, CodeActStrategy, strategy
from nooa.agentdoc import doc
from nooa.config import CodeActConfig

class SummaryAgent(Agent):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
    async def summarize(self, text: str) -> str:
        """Return a concise title that captures the text's central subject.

        Do not copy the first line unless it already functions as that title.
        """
        ...
```

## Do not pull it when

- A reasoning node must be added, removed, split, or merged → `topology`.
- Earlier conclusions are unavailable or a separate context is required → `topology`.
- The missing behavior is codable and should be enforced → `topology`.
- The agent needs an optional callable capability → `tools`.
- The missing rule is reusable across tasks or methods → `context`.
- The prompt is correct but the model cannot follow it → `models_and_configs`.

## Evidence of success

The corrected intermediate judgment is visible in traces, downstream nodes receive a
stable typed result, the same logical error disappears on varied held-out inputs, and
the change does not add latency without measurable accuracy gain.
