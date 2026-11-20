<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; do not edit. -->

> Expose or repair a tool or cohesive collection of tools that the agent may invoke dynamically. Covers: `add_tool`, `edit_tool`, `remove_tool`.

# Lever: Tools

## Why pull this lever?

Pull this lever when behavior can be encoded as code, but should not run every time. A
tool or collection of tools gives the LLM a capability and makes it available when
relevant. These operations can use a shell, browser, database, service, filesystem,
or local calculation.

The examples use NOOA where they show framework APIs, but the same principles apply to
equivalent mechanisms in other frameworks.

## Choose the subtype

| Situation | Optimization type |
| --- | --- |
| The agent lacks a callable capability or cohesive collection of tools it may need during reasoning | `add_tool` |
| An existing tool or collection has the wrong signature, description, attachment, input, output, permission, scope, retry, or failure contract | `edit_tool` |
| A tool or collection is unused, redundant, misleading, or its results are consistently ignored | `remove_tool` |

## Approach: add an agent-callable capability

`add_tool` can add one callable or a cohesive collection of tools. The subtype name
does not limit the number of public operations. Related tools may share state, loaders,
helpers, modules, tests, registration, and usage guidance. Give each operation a clear
typed contract, bounded permissions and outputs, and useful error behavior. Register
every intended operation so the LLM can choose among them independently; do not hide
the collection behind an opaque dispatcher solely to satisfy the singular subtype name.
Scope the collection to the diagnosed capability and avoid unrelated operations.
Unconditional Python calls belong under `topology`.

A tool both implements an operation and advertises that operation as an affordance in
the model's action space. The LLM-backed method still chooses whether, when, and with
which arguments to invoke it.

### Positive example: a reusable SWE repository-exploration tool

Evidence: an SWE agent repeatedly lists the same directories and dumps entire files,
truncating useful code before it can inspect the relevant implementation. A cohesive
repair gives it file discovery and bounded, numbered source excerpts through one
read-only collection of tools. `find_files` and `read_file` are independently callable
operations sharing one repository root. File matching and reading are code; deciding which implementation
to investigate remains model judgment. Reuse Git's tracked-file index instead of
implementing repository discovery from scratch.

```python
from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path

from git import Repo
from pydantic import BaseModel


class RepositoryFiles(BaseModel):
    paths: list[str]
    truncated: bool


class SourceExcerpt(BaseModel):
    path: str
    start_line: int
    lines: list[str]
    truncated: bool


class RepositoryTools:
    """Explore tracked paths and bounded source excerpts in one Git working tree."""

    def __init__(self, root: Path) -> None:
        self._repo = Repo(root)
        working_tree = self._repo.working_tree_dir
        if working_tree is None:
            raise ValueError("A Git working tree is required")
        self.root = Path(working_tree).resolve()

    def find_files(self, pattern: str = "*", limit: int = 50) -> RepositoryFiles:
        """Match repository-relative tracked paths with fnmatch patterns."""
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        paths = self._repo.git.ls_files("-z").split("\0")
        matches = sorted(path for path in paths if path and fnmatchcase(path, pattern))
        return RepositoryFiles(paths=matches[:limit], truncated=len(matches) > limit)

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 80) -> SourceExcerpt:
        """Read up to 200 UTF-8 lines of at most 500 characters, starting at a 1-based line."""
        relative = Path(path)
        target = (self.root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(self.root):
            raise ValueError("Use a repository-relative source path outside .git")
        if ".git" in relative.parts or ".git" in target.relative_to(self.root).parts:
            raise ValueError("Use a repository-relative source path outside .git")
        if start_line < 1 or not 1 <= max_lines <= 200:
            raise ValueError("Use a positive start_line and max_lines between 1 and 200")
        if target.stat().st_size > 1_000_000:
            raise ValueError("File exceeds the 1 MB source-excerpt limit")
        with target.open(encoding="utf-8") as stream:
            lines = [line.rstrip("\n") for line in islice(stream, start_line - 1, start_line + max_lines)]
        selected = lines[:max_lines]
        return SourceExcerpt(
            path=relative.as_posix(),
            start_line=start_line,
            lines=[line[:500] for line in selected],
            truncated=len(lines) > max_lines or any(len(line) > 500 for line in selected),
        )
```

Attach `RepositoryTools(root)` to the actual agent and expose both public operations
in the framework's tool context, as the SQL example below does. For instance, a solver
can call `find_files("*parser*.py")`, choose a returned path, and request a bounded
`read_file(path, start_line=40, max_lines=60)` excerpt. Preserve useful existing search
tools; this capability does not claim to rank relevance or find callers.

Test this code against a synthetic Git repository: tracked versus untracked files,
deterministic path ordering, empty matches, exact excerpt boundaries, visible
truncation, invalid limits, missing or non-UTF-8 files, and rejected traversal or
escaping symlinks. Check that the existing agent path can actually invoke the tool.
These are candidate-owned tests, not protected benchmark verifier tests. Adapt the
interface and dependencies to the target framework; do not add a repository tool to
an unrelated agent merely because this example exists.

A weak repair adds "explore the repository carefully" to the prompt or returns another
unbounded file dump. Another weak repair builds a speculative repository-analysis
framework unrelated to the observed discovery and truncation failures. If the existing
tool already finds the right file and only its excerpt boundary is wrong, fix that
boundary and test it in place rather than replacing the working capability.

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
