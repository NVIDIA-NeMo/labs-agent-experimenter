# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from nooa import Skill
from pydantic import BaseModel, ConfigDict, Field, model_validator

from experimenter.env_references import resolve_env_references


class ModelCatalogEntry(BaseModel):
    """One curated model choice for ModelsAndConfigsLever."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(
        min_length=1,
        description="Model identifier.",
    )
    provider: str = Field(
        min_length=1,
        description="Model provider.",
    )
    range: str = Field(
        min_length=1,
        description="Capability or cost range.",
    )
    notes: str = Field(
        min_length=1,
        description="Short model notes.",
    )
    endpoint: str | None = Field(
        default=None,
        min_length=1,
        description="Optional endpoint override. Uses default_endpoint when omitted.",
    )
    api_key_env: str | None = Field(
        default=None,
        min_length=1,
        description="Optional API key environment variable override. Uses default_api_key_env when omitted.",
    )


class ModelCatalog(BaseModel):
    """Schema for assets/models.yaml."""

    model_config = ConfigDict(extra="forbid")

    default_endpoint: str = Field(
        min_length=1,
        description="Default inference endpoint.",
    )
    default_api_key_env: str = Field(
        min_length=1,
        description="Default API key environment variable.",
    )
    id_field: str = Field(
        pattern="^model_id$",
        description="Model identifier field name.",
    )
    models: list[ModelCatalogEntry] = Field(
        min_length=1,
        description="Curated model entries.",
    )

    @model_validator(mode="after")
    def model_ids_are_unique(self) -> "ModelCatalog":
        """Validate that all model_id values in the catalog are unique.

        Returns:
            ModelCatalog: the validated catalog instance.

        Raises:
            ValueError: if any model_id appears more than once.

        """
        seen: set[str] = set()
        duplicates: set[str] = set()
        for model in self.models:
            if model.model_id in seen:
                duplicates.add(model.model_id)
            seen.add(model.model_id)

        if duplicates:
            duplicate_list = ", ".join(sorted(duplicates))
            raise ValueError(f"Duplicate model_id values: {duplicate_list}")
        return self


class PromptsLever(Skill):
    """Fix how one existing LLM-backed agentic method judges its inputs when its facts and graph are already correct. Covers: `edit_method`, `make_method_abstract`.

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
            \"\"\"Locate the bug in production code.

            Judge implementation behavior separately from the test expectation. Return the
            production symbol and evidence before deciding whether the expectation is wrong.
            \"\"\"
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
            \"\"\"Read README.md and list repository files before investigating.\"\"\"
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
            \"\"\"Investigate the issue using the guaranteed repository context.\"\"\"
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
            \"\"\"Return a concise title that captures the text's central subject.

            Do not copy the first line unless it already functions as that title.
            \"\"\"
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
    """


class ToolsLever(Skill):
    """Expose or repair a tool or cohesive collection of tools that the agent may invoke dynamically. Covers: `add_tool`, `edit_tool`, `remove_tool`.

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
        \"\"\"Explore tracked paths and bounded source excerpts in one Git working tree.\"\"\"

        def __init__(self, root: Path) -> None:
            self._repo = Repo(root)
            working_tree = self._repo.working_tree_dir
            if working_tree is None:
                raise ValueError("A Git working tree is required")
            self.root = Path(working_tree).resolve()

        def find_files(self, pattern: str = "*", limit: int = 50) -> RepositoryFiles:
            \"\"\"Match repository-relative tracked paths with fnmatch patterns.\"\"\"
            if not 1 <= limit <= 200:
                raise ValueError("limit must be between 1 and 200")
            paths = self._repo.git.ls_files("-z").split("\\0")
            matches = sorted(path for path in paths if path and fnmatchcase(path, pattern))
            return RepositoryFiles(paths=matches[:limit], truncated=len(matches) > limit)

        def read_file(self, path: str, start_line: int = 1, max_lines: int = 80) -> SourceExcerpt:
            \"\"\"Read up to 200 UTF-8 lines of at most 500 characters, starting at a 1-based line.\"\"\"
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
                lines = [line.rstrip("\\n") for line in islice(stream, start_line - 1, start_line + max_lines)]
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
                "Inspect this tool when schema exploration is relevant.\n{doc(self.sql)}"
            )

        @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
        async def explore_sql(self, query: str) -> str:
            \"\"\"Inspect relevant schemas before constructing joins with ``self.sql``.\"\"\"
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
                "Inspect this tool when fee rules may apply.\n{doc(self.fees)}"
            )

        @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
        async def quote(self, order: Order) -> Quote:
            \"\"\"Call ``self.fees.calculate`` before returning the quote.\"\"\"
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
            \"\"\"Explain the quote using the already-computed authoritative fees.\"\"\"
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
                "Inspect this tool when fee rules may apply.\n{doc(self.fee_applicability)}"
            )

        @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=20)))
        async def solve(self, instruction: str) -> str:
            \"\"\"Use the fee-tool context when its applicability trigger holds.\"\"\"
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
    """


class ContextLever(Skill):
    """Change the information supplied to the LLM. Covers: `edit_context`, `add_skill`, `edit_skill`, `remove_skill`.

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
    """


class TopologyLever(Skill):
    """Change developer-controlled execution, graph topology, or context boundaries. Covers concrete methods, LLM-backed agentic methods, and subagents.

    # Lever: Topology

    ## Why pull this lever?

    Pull this lever when Python can encode the sequence of actions and determine when they
    must run. Use it for Python-controlled calls, emitting events or notices, history
    handling, graph changes, and subagent boundaries.

    The examples use NOOA where they show framework APIs, but the same principles apply to
    equivalent mechanisms in other frameworks.

    ## Choose the subtype

    ### Enforced deterministic execution

    | Situation | Optimization type |
    | --- | --- |
    | A codable operation is missing from a program-controlled execution point whose applicability Python can determine | `add_concrete_method` |
    | Concrete logic, signature, call-site wiring, error handling, output path, or schema is wrong | `edit_concrete_method` |
    | A concrete helper is unused or superseded | `remove_concrete_method` |
    | An LLM-backed method performs fully specifiable mechanical work | `make_method_concrete` |

    ### LLM-backed graph topology in the same context

    | Situation | Optimization type |
    | --- | --- |
    | A distinct reasoning phase with a typed handoff is missing | `add_method` |
    | A reasoning node contributes no unique judgment or transformation | `remove_method` |
    | One method mixes phases and loses intermediate conclusions | `split_method` |
    | Adjacent methods merely paraphrase each other, repeating instructions or evidence without adding a distinct result | `merge_method` |

    ### Isolated context

    | Situation | Optimization type |
    | --- | --- |
    | Work needs a separate history, instructions, tools, model, or state | `add_subagent` |
    | A subagent provides no useful isolation and only adds overhead | `remove_subagent` |

    ## Approach: enforce a deterministic edge

    When Python knows the operation applies, call it from the workflow and pass its typed
    result to the LLM-backed method. A helper is not wired until a real caller invokes it.
    Do not invent that caller: name it or add the routing edge. If an LLM must interpret an
    open-ended request to decide relevance, the helper is a `tool`, not topology.

    ### Positive example: guarantee a mandatory parsing step

    ```python
    class SWEAgent(Agent):
        def parse_failures(self, output: str) -> list[str]:
            return [
                line.removeprefix("FAILED ").strip()
                for line in output.splitlines()
                if line.startswith("FAILED ")
            ]

        async def solve(self, issue: str, repo: str) -> Patch:
            output = await self.run_tests(repo)
            failures = self.parse_failures(output)
            return await self._write_patch(issue, failures)
    ```

    Repair recoverable failures with useful fallback results instead of process exits, and
    match verifier-required output paths and schemas.

    ### Negative example: invent brittle routing for a model-chosen operation

    ```python
    class DataAgent(Agent):
        async def answer(self, request: str) -> Answer:
            schema = None
            if any(word in request.lower() for word in ("table", "sql", "database")):
                schema = self.inspect_database()
            return await self.reason(request, schema=schema)
    ```

    This keyword guard cannot reliably determine whether database inspection is relevant;
    that decision requires interpreting the request. Expose inspection as a `tool` so the
    LLM-backed method can choose it, instead of inventing a program-controlled edge.

    ### Positive example: warn before the next tool decision

    If traces show the agent continuing to call tools until its deadline, add a concrete
    clock check at the tool boundary. The existing dispatcher must call it after recording
    the tool result, so the warning appears in recent history before the next decision.
    A method the agent may choose to call does not provide the same guarantee.

    ```python
    from time import monotonic

    from nooa.events import Feedback

    class ResearchAgent(Agent):
        def time_warning(self) -> str | None:
            remaining = self.deadline - monotonic()
            if remaining >= 60:
                return None
            return f"Only {max(0, remaining):.0f}s remain; finish with the evidence collected."

        async def step(self, tool_call: ToolCall) -> ToolResult:
            result = await self.execute_tool(tool_call)
            if warning := self.time_warning():
                self.event_manager.add(Feedback(content=warning))
            return result
    ```

    `Feedback` is a model-visible user-role event. Keep the runner's hard timeout; the
    reminder only helps the agent decide how to use its remaining time.

    ## Approach: change method topology

    Add a method only for a distinct analytical concern with a typed output. Split at
    natural phase boundaries such as evidence gathering versus inference. Merge adjacent
    methods when one merely restates the other. Remove a method only after traces show no
    unique contribution. Update the public entrypoint and every typed handoff.

    ### Positive example: compact history after a tool result

    If earlier tool results crowd out the next decision, add a compaction step after the
    tool returns. Summarize completed turns and replace them in the active history that
    the model reads. Keep the originals in an archive if later inspection is needed.

    ```python
    class ResearchAgent(Agent):
        async def compact_history(self, old_turns: list[Turn]) -> Summary:
            return await self.summary_model.summarize(old_turns)

        async def step(self, tool_call: ToolCall) -> ToolResult:
            result = await self.execute_tool(tool_call)
            if self.history.token_count() > self.context_budget:
                old_turns = self.history.completed_turns_to_compact()
                if old_turns:
                    summary = await self.compact_history(old_turns)
                    self.history.replace(old_turns, summary)
            return result
    ```

    The summary call uses a separate context, so its own transcript does not refill the
    active history. The typed summary is the new method's handoff; the caller must replace
    the selected active history before the next model call. Keep the current tool exchange
    intact.

    ## Approach: isolate context with a subagent

    Add a subagent because work should not share the main history—not merely because it has
    several steps. Give it its own relevant context and pass only typed inputs and outputs.
    Remove it when isolation gives no measured benefit; retain it if collapsing contexts
    causes overflow, lost conclusions, or inconsistent results.

    ## Do not pull it when

    - The LLM-backed method must recognize whether the current task needs a capability and
      choose when to call it → `tools`, even if the capability is local and deterministic.
    - One existing method judges correct facts incorrectly → `prompts`.
    - Selectively relevant reusable knowledge is absent → `context`.
    - The graph is sound and only capacity or a limit fails → `models_and_configs`.

    ## Evidence of success

    Traces show the intended node and edge; enforced operations always run when
    applicable; typed conclusions survive between phases; subagents have genuinely
    isolated context; and redundant nodes disappear without unjustified latency.
    """


class ModelsAndConfigsLever(Skill):
    """Change model assignments or demonstrated runtime limits after ruling out design defects. Covers: `add_llm`, `edit_llm`, `remove_llm`, `edit_config`.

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
    """

    def __init__(self, model_catalog_path: Path | None = None, **kwargs: Any):
        """Initialize the lever with an optional model catalog override."""
        super().__init__(**kwargs)
        self._model_catalog_path = model_catalog_path

    def read_model_catalog(self, *, resolve_endpoints: bool = True) -> ModelCatalog:
        """Return the validated model catalog available to model/config changes.

        Args:
            resolve_endpoints: Replace ``${NAME}`` references in endpoints with environment
                values; a missing variable raises ValueError. Pass False to read only model IDs.
        """
        if self._model_catalog_path is not None:
            raw_catalog = self._model_catalog_path.read_text()
        else:
            catalog_ref = resources.files("experimenter").joinpath("assets/models.yaml")
            try:
                raw_catalog = catalog_ref.read_text()
            except FileNotFoundError:
                catalog_path = Path(__file__).resolve().parents[2] / "assets/models.yaml"
                raw_catalog = catalog_path.read_text()
        payload = yaml.safe_load(raw_catalog)
        if resolve_endpoints and isinstance(payload, dict):
            payload["default_endpoint"] = resolve_env_references(
                payload.get("default_endpoint"), source="the model catalog's default_endpoint"
            )
            for entry in payload.get("models") or []:
                if isinstance(entry, dict) and "endpoint" in entry:
                    entry["endpoint"] = resolve_env_references(
                        entry["endpoint"], source=f"the model catalog endpoint of {entry.get('model_id')}"
                    )
        return ModelCatalog.model_validate(payload)


class Optimize(Skill):
    """Choose one primary optimization lever from the nearest evidence-backed root cause.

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
    """

    def __init__(self, model_catalog_path: Path | None = None, **kwargs: Any) -> None:
        """Expose the five optimization lever cards."""
        super().__init__(**kwargs)
        self.prompts = PromptsLever()
        self.tools = ToolsLever()
        self.context = ContextLever()
        self.topology = TopologyLever()
        self.models_and_configs = ModelsAndConfigsLever(model_catalog_path=model_catalog_path)
