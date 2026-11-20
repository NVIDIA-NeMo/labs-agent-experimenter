# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast  # noqa: D100, F401
import json
import re  # noqa: F401
from collections import Counter  # noqa: F401
from collections.abc import Sequence
from pathlib import Path

from nooa import hidden

from experimenter.entities import Dataset, Task
from experimenter.experimenter.components.evaluator import Evaluator

from .proposer import CodeChange

# Construction, orchestration, and registry dependencies are normal Python plumbing,
# not capabilities for the code-editing model. Keep only the compact analysis toolkit
# and types used by its visible API in the generated-code namespace.
with hidden:
    import asyncio
    import logging
    import shlex
    import shutil
    from typing import Any

    from nooa import Agent, CodeActStrategy, Context, strategy
    from nooa.agentdoc import doc, spec
    from nooa.agents import TokenBudgetSummarizer
    from nooa.config import CodeActConfig
    from nooa.config.summarizer_config import TokenBudgetConfig
    from nooa.skill import Skill
    from nooa.skill_registry import SkillRegistry
    from nooa.tools import Match, ShellResult, TodoManager
    from pydantic import BaseModel, Field
    from ruff import find_ruff_bin

    from experimenter.entities import Candidate, Proposal
    from experimenter.experimenter import roles
    from experimenter.experimenter.seam import BuilderContext
    from experimenter.model_clients import get_component_model

    from .cards import Optimize
    from .proposer import CODE_CHANGE
    from .task_shell import RemoteShellTools, TaskShellTools, task_shell_context_documentation
    from .tools import GuardedShellTools
    from .util import active_skills_prompt, load_framework_skills

    logger = logging.getLogger(__name__)


@hidden
class CodeEditBuilderConfig(BaseModel):
    """Store tuning parameters for CodeEditBuilder optimization."""

    max_summary_tokens: int = Field(
        default=80_000,
        description="Max tokens the token-budget summarizer may use.",
    )
    max_fix_attempts: int = Field(
        default=2,
        ge=0,
        description="Max repair passes after task-shell validation finds a concrete candidate defect.",
    )
    max_primary_change_units: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional maximum number of cohesive capability changes per proposal. "
            "Supporting methods, modules, tests, wiring, and agent-facing text belong to their capability."
        ),
    )
    max_architecture_doc_iterations: int = Field(
        default=100,
        gt=0,
        description="Max CodeAct iterations allowed to write architecture.md. Raise it for agents with many source files.",
    )
    model_catalog_path: Path | None = Field(
        default=None,
        description="Optional YAML model catalog path overriding the packaged assets/models.yaml.",
    )


@hidden
async def _close_remote_shell(remote_shell: RemoteShellTools) -> None:
    """Finish remote cleanup even when the surrounding build is cancelled."""
    cleanup = asyncio.create_task(remote_shell.close())
    try:
        await asyncio.shield(cleanup)
    except asyncio.CancelledError:
        await cleanup
        raise


@hidden
class ArchitectureSkill(Skill):
    """Guide to writing architecture documentation for an agent.

    An architecture documentation file is a factual, human- and LLM-readable snapshot of an agent's
    components, written as a Mermaid flowchart with source-backed contracts and descriptions.
    The optimizer reads it to understand what can be changed, including tool descriptions that
    shape how the model chooses and uses tools.

    ---

    ## Core concepts

    An agent is a graph of components. Regardless of framework, every agent has:

    | Concept | What it is |
    | ------- | ---------- |
    | **Prompt** | The string, template, or policy object that shapes what the LLM is asked |
    | **Method** | A callable the agent invokes to interact with the world (search, SQL, API, bash, files, etc.). A tool at agent disposal. |
    | **Stochastic Method** | A callable the agent invokes to interact with the world using a LLM (e.g. a tool that uses a LLM). A tool at agent disposal. |
    | **Subagent** | Another agent/executor instance the component delegates work to (e.g. a planner agent) |
    | **Model config** | Which LLM model and with what parameters (temperature, max_tokens, etc.) |
    | **Skills** | A collection of methods and knowledge that the agent can use to interact with the world |
    | **Association arrows** | The arrows that connect the components in the diagram |


    Based on the framework of choice, the components look different.
    Some popular frameworks example:

    **NeMo OO Agents**

    ```python
    from nooa import Agent, TextSkill
    from nooa.unifiedllm import get_llm_client

    llm = get_llm_client("aws/anthropic/claude-haiku-4-5-v1")  # model config

    class ResearchAgent(Agent, llm=llm):
        '''You are a research assistant.'''  # system prompt

        def __init__(self):
            super().__init__()
            self.rules = TextSkill(path=".claude/skills/domain-rules")  # skill

        async def search(self, query: str) -> list[str]:      # deterministic method
            return http_search(query)

        async def summarize(self, hits: list[str]) -> str:    # stochastic method (LLM)
            '''Summarize the search hits into a concise paragraph.'''  # method prompt
            ...

        async def run(self, question: str) -> str:            # stochastic method (LLM)
            '''Answer the question by searching and summarizing.'''  # method prompt
            ...
    ```

    **LangGraph / LangChain**

    ```python
    from langgraph.graph import StateGraph, START, END
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o", temperature=0)    # model config

    @tool
    def search(query: str) -> list[str]:                  # deterministic method
        return http_search(query)

    def call_model(state):                                # stochastic method (LLM node)
        prompt = "You are a research assistant. Answer questions precisely."  # method prompt
        messages = [{"role": "system", "content": prompt}] + list(state["messages"])
        return {"messages": [model.bind_tools([search]).invoke(messages)]}

    graph = StateGraph(State)
    graph.add_node("agent", call_model)
    graph.add_edge(START, "agent")
    ```

    **Deep Agents (LangChain)**

    ```python
    from langchain_nvidia_ai_endpoints import create_deep_agent
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI

    summarize_llm = ChatOpenAI(model="gpt-4o-mini")       # model config (per-tool)

    @tool
    def search(query: str) -> list[str]:                  # deterministic method
        return http_search(query)

    @tool
    def summarize(hits: list[str]) -> str:                # stochastic method (LLM)
        prompt = "Summarize the search hits into a concise paragraph."  # method prompt
        return summarize_llm.invoke([
            {"role": "system", "content": prompt},
            {"role": "user", "content": str(hits)},
        ]).content

    agent = create_deep_agent(
        model="anthropic:claude-sonnet-4-5",              # model config
        tools=[search, summarize],                        # methods
        system_prompt="Answer questions precisely.",      # system prompt
        skills=["domain-rules"],                          # skills
    )
    ```

    Understand how each framework defines the components and the relationships between them.

    ---

    ## Scope — what to include and what to exclude

    The diagram must contain ONLY components the optimizer can improve. Include and exclude strictly:

    **Include:**
    - All components listed above (agents, subagents, methods, tools, skills, prompts, etc.)
    - Default configuration (models being used, tool configurations, etc.)
    - Model-visible tool descriptions from docstrings, tool decorators, or MCP tool schemas.

    Keep every claim grounded in the current source or inspected tool schema. Distinguish schema
    validation from instructions: a description requesting evidence is not a validator proving it.
    Show an unresolved environment setting as a setting, not a guessed runtime value. Do not add
    dependency history, performance claims, recommendations, or inferred tool guarantees.


    **Exclude — do not diagram these:**
    - Any infrastructure code (e.g. web framework, database, logging, monitoring, feature-flag plumbing, etc.) around the agent.
    - Non default configuration (e.g. tool configurations, model configurations, etc.)
    - Anything that's not strictly called by the agent (e.g. code that is not part of the agent's logic, such as setup code, testing code, etc.)
    - Legacy paths or non default paths that are not exercised in the current evaluation

    **Default path tracing:** When the entrypoint dispatches based on a feature flag or if/else,
    follow only the actively exercised branch based on the entrypoint. Check for flags, env variables and default runner.

    When in doubt: if the optimizer changing this component would not affect agent behavior on the task, exclude it.

    ---

    ## Format

    `architecture.md` has three sections: a **Mermaid flowchart**, **Types**, and **Prompts**.
    Prompts includes the complete model-visible tool descriptions as well as agent prompts.

    ### Section 1 — Mermaid flowchart

    > **Mental model, not a code transcript.** The diagram is a friendly visualization of agent
    > topology — it is meant to be readable by humans and useful to the optimizer, not a one-to-one
    > copy of implementation details. For example, a dict of tool callables
    > (`self.TOOLS = {'search': search_fn}`) may be shown as individual method nodes because that
    > conveys the logical structure more clearly. What matters is capturing *what the agent can do
    > and how components relate*, not mirroring every syntactic choice in the source.
    > It is meant to be an execution overview of the agent, not a detailed code transcript.

    A mermaid `flowchart TD`. Every node is one of four types:

    **Node shapes:**

    Use `<br/>` for line breaks inside node labels — `\n` is not valid Mermaid syntax.

    | Node type | Mermaid syntax | When to use |
    | --------- | -------------- | ----------- |
    | Agent | `id{{"Name<br/>model: model-id<br/>system: <truncated><br/>skills: s1 · s2"}}` | The agent itself — hexagon. Omit `skills:` line if none. |
    | Method | `id["name<br/>in:  arg: Type<br/>out: ReturnType<br/>description: <source excerpt>"]` | Deterministic callable with real logic (dispatch, transform, branch) — no LLM involved. Rectangle. Include its tool description when exposed to the model. Pure `await`-sequence methods are invisible — see rule below. |
    | Stochastic method | `id(["name*<br/>in:  arg: Type<br/>out: ReturnType<br/>prompt: <truncated>"])` | LLM-driven callable. Stadium shape. Append `<br/>model: override` only when the method overrides the agent's default model. |
    | Subagent | `subgraph AgentName["AgentName · model: model-id · system: <truncated>"]` ... `end` | Delegates work to another agent. Use a Mermaid subgraph containing the subagent's method nodes. |

    Truncate long strings to ~60 chars with `...` — the prompts appendix holds verbatim content.

    **Tool descriptions are part of the architecture.** Each tool node shows its own inputs,
    output, and a short verbatim description excerpt. Keep the complete description in a
    `Tool descriptions` subsection of Prompts, identified by callable name and source location.
    Include parameter descriptions and return/error guidance when present. If a tool has no
    description, state `description: not provided`; do not invent one. Resolve inherited methods
    from the implementation actually used by the agent, and use the registered description for
    dynamically discovered tools. If that metadata is unavailable, say so.

    Group tool collections such as ShellTools in a subgraph with separate method nodes. Do not
    merge unrelated call signatures into a fictional aggregate tool contract. A diagram showing
    only selected methods must label that selection; the appendix identifies the exposed surface.

    **Arrow types:**

    | Arrow | Meaning |
    | ----- | ------- |
    | `A --> B` | Forced path: A always invokes B — enforced by code (explicit `await self.B()`, `graph.add_edge`, etc.) |
    | `A -.-> B` | Optional path: A may invoke B — the LLM decides at runtime |

    **Critical rule:** prompt-instructed sequences are dashed, not solid. A stochastic method's
    prompt may say "always call X then Y" but the LLM may still deviate — only Python code or
    graph edges that unconditionally invoke a method justify a solid arrow.

    **Sequence vs fan-out:** When an orchestrator method calls A then B then C in code, draw a
    chain `run --> A --> B --> C`, not a fan-out `run --> A`, `run --> B`, `run --> C`. The arrow
    shows execution sequence, not just who owns whom.

    **Tool access:** If a method (class or other callable) is accessible from a stochastic method, draw a dashed arrow FROM
    that method TO the method. A method (class or other callable) is accessible if it is reachable from that method at runtime
    — e.g. `self.shell`, a module-level instance, or a closure variable. Accessibility, not call
    frequency, determines the arrow.

    **Invisible sequencers:** If a method's body consists entirely of `await` calls to other
    methods in sequence, omit it from the diagram. The diagram IS the graph that method builds.
    The agent hexagon connects directly to the first step in the chain.

    **Labeled solid arrows:** Label every solid arrow with the data flowing between steps:
    `A -->|param: Type| B`. If one step's output flows to multiple downstream steps, draw a
    labeled arrow for each downstream node. Dashed arrows are not labeled — LLM-decided data
    flow is not deterministic.

    **Mermaid edge label quoting:** If a label contains `[`, `]`, `<`, or `>`, wrap the entire
    label in double quotes: `A -->|"list[T]"| B`. Plain `|param: Type|` is fine when no special
    characters are present.

    Node labels use `<br/>` for line breaks. Each node type has a fixed field order:

    **Agent / Subagent fields** (include only fields that apply):
    ```
    AgentName
    model: <model-id>
    system: <first ~60 chars of system prompt>...
    skills: skill1 · skill2
    ```

    **Method fields** (deterministic — no LLM, rectangle `[...]`):
    ```
    method_name
    in:  param1: Type, param2: Type
    out: ReturnType
    description: <first ~60 chars of the model-visible tool description>...
    ```

    **Stochastic method fields** (LLM-driven, stadium `([...])`, always ends with `*`):
    ```
    method_name*
    in:  param1: Type, param2: Type
    out: ReturnType
    prompt: <first ~60 chars>...
    model: <override-id>       ← only when different from agent default
    temperature: N             ← only when explicitly set non-default
    max_tokens: N              ← only when explicitly set non-default
    ```

    ---

    **Example 1 — NeMo OO: agent with skills, LLM tool dispatch**

    Demonstrates: agent hexagon with skills, stochastic methods, tool nodes,
    solid entrypoint from framework, all LLM-driven calls dashed.

    ```python
    class MyAgent(Agent, llm=get_default_model()):
        '''You are a research assistant.'''

        def __init__(self):
            self.shell = ShellTools()
            self.domain = TextSkill(path=".claude/skills/domain.md")

        async def solve_task(self, task_input: str) -> str:
            '''Solve the task using available tools.'''
            ...

        async def summarize(self, text: str) -> str:
            '''Summarize the text into a concise paragraph.'''
            ...
    ```

    ```mermaid
    flowchart TD
        MyAgent{{"MyAgent<br/>model: claude-opus-4-5<br/>system: You are a research assistant.<br/>skills: domain"}}

        subgraph shell["ShellTools (selection)"]
            shell_run["shell.run<br/>in: command: str<br/>out: ShellResult<br/>description: Run a shell command in the persistent session..."]
            shell_read["shell.read<br/>in: path: str<br/>out: Match<br/>description: Read a file (or line range) -&gt; Match object."]
        end
        solve_task(["solve_task*<br/>in:  task_input: str<br/>out: str<br/>prompt: Solve the task using available tools."])
        summarize(["summarize*<br/>in:  text: str<br/>out: str<br/>prompt: Summarize the text into a concise paragraph."])

        MyAgent --> solve_task
        solve_task -.-> summarize
        solve_task -.-> shell_run
        solve_task -.-> shell_read
        summarize -.-> shell_run
        summarize -.-> shell_read
    ```

    `MyAgent --> solve_task` solid: framework calls `solve_task` as the entrypoint in code.
    Everything else dashed: the LLM inside `solve_task` freely decides what to call.
    Both `solve_task` and `summarize` get dashed tool arrows — every stochastic method can use tools.

    ---

    **Example 2 — LangGraph: hard-wired graph edges, deterministic node, tool choice**

    Demonstrates: `add_edge` produces solid arrows, deterministic method (rectangle, no LLM),
    dashed tool choice when dispatch depends on runtime state.

    ```python
    SYSTEM = "You are a planner. Break the query into sub-steps."

    class PlannerAgent:
        def __init__(self):
            self.llm = ChatNVIDIA(model="meta/llama-3.1-70b-instruct")
            self.TOOLS = {"search": search_tool, "sql": sql_tool}

        def create_plan(self, state: AgentState) -> AgentState:
            # LLM call
            ...

        def execute_step(self, state: AgentState) -> AgentState:
            # deterministic dispatch — reads state["plan"][0]["tool"], no LLM
            result = self.TOOLS[state["plan"][0]["tool"]](state["plan"][0]["input"])
            state["result"] = result
            return state

        def generate_final_answer(self, state: AgentState) -> AgentState:
            # LLM call
            ...

        def create_graph(self):
            graph = StateGraph(AgentState)
            graph.add_edge("plan", "execute")    # hard-wired
            graph.add_edge("execute", "answer")  # hard-wired
            return graph.compile()
    ```

    ```mermaid
    flowchart TD
        PlannerAgent{{"PlannerAgent<br/>model: meta/llama-3.1-70b-instruct<br/>system: You are a planner. Break the query into sub-steps."}}

        create_plan(["create_plan*<br/>in:  state: AgentState<br/>out: AgentState<br/>prompt: You are a planner. Break the query into sub-steps."])
        execute_step["execute_step<br/>in:  state: AgentState<br/>out: AgentState"]
        generate_final_answer(["generate_final_answer*<br/>in:  state: AgentState<br/>out: AgentState<br/>prompt: Summarize: {state[result]}"])
        search["search_tool<br/>in:  query: str<br/>out: list[str]"]
        sql["sql_tool<br/>in:  query: str<br/>out: str"]

        PlannerAgent --> create_plan
        create_plan --> execute_step
        execute_step -.-> search
        execute_step -.-> sql
        execute_step --> generate_final_answer
    ```

    Solid arrows: `add_edge` calls in Python code. `execute_step` is a rectangle (no LLM).
    Dashed to tools: `execute_step` reads `state["plan"][0]["tool"]` at runtime — either tool.

    ---

    **Example 3 — Code-enforced sequence with model override and generation params**

    Demonstrates: explicit Python `await` chain produces solid arrows; stochastic method
    with a different model and non-default temperature; deterministic orchestrator method.
    The model getters here belong to the example application under test, not Experimenter.

    ```python
    class WriterAgent(Agent, llm=get_default_model()):
        '''You are a writing assistant. Draft and refine content.'''

        def __init__(self):
            self.style = TextSkill(path=".claude/skills/style.md")
            self.tone  = TextSkill(path=".claude/skills/tone.md")

        async def draft(self, brief: str) -> str:
            '''Write a first draft from the brief.'''
            ...

        @strategy(PredictStrategy(), llm=get_fast_model(), temperature=0.0)
        async def critique(self, draft: str) -> str:
            '''List exactly three weaknesses in the draft. Be terse.'''
            ...

        async def revise(self, draft: str, notes: str) -> str:
            '''Revise the draft to address every critique note.'''
            ...

        async def run(self, brief: str) -> str:
            # explicit await chain — deterministic Python, not LLM-driven
            draft  = await self.draft(brief)
            notes  = await self.critique(draft)
            return await self.revise(draft, notes)
    ```

    ```mermaid
    flowchart TD
        WriterAgent{{"WriterAgent<br/>model: claude-opus-4-5<br/>system: You are a writing assistant. Draft and refine content.<br/>skills: style · tone"}}

        draft(["draft*<br/>in:  brief: str<br/>out: str<br/>prompt: Write a first draft from the brief."])
        critique(["critique*<br/>in:  draft: str<br/>out: str<br/>prompt: List exactly three weaknesses in the draft. Be terse.<br/>model: claude-haiku-4-5<br/>temperature: 0.0"])
        revise(["revise*<br/>in:  draft: str, notes: str<br/>out: str<br/>prompt: Revise the draft to address every critique note."])

        WriterAgent -->|brief: str| draft
        draft -->|draft: str| critique
        draft -->|draft: str| revise
        critique -->|notes: str| revise
    ```

    `run` is invisible — it is a pure `await`-sequence method, so the diagram encodes what it builds.
    `WriterAgent` connects directly to `draft`, the first step, labeled with the input type.
    `draft` fans to both `critique` and `revise` because both consume its output.
    `critique` carries `model:` and `temperature:` because both differ from the agent default.

    ---

    **Example 4 — Multi-agent: subagent as nested subgraph, execution chain**

    Demonstrates: subagent as a Mermaid `subgraph` containing its method nodes, execution
    sequence as a chain (not fan-out), every stochastic method gets dashed arrows to all tools.

    ```python
    class Orchestrator(Agent, llm=get_default_model()):
        '''You are an optimization orchestrator.'''

        def __init__(self):
            self.shell = GuardedShellTools(...)
            self.analyzer = AnalyzerAgent(...)

        async def propose_improvements(self, analysis: str) -> list[Improvement]:
            '''Propose candidate improvements based on the analysis.'''
            ...

        async def implement_improvement(self, candidate: Candidate) -> None:
            '''Implement the proposed improvement in agent source.'''
            ...

        async def run(self, dataset: Dataset) -> None:
            analysis = await self.analyzer.analyze_trace(...)  # explicit subagent call
            proposal = await self.propose_improvements(analysis)
            await self.implement_improvement(proposal)
    ```

    ```mermaid
    flowchart TD
        Orchestrator{{"Orchestrator<br/>model: claude-opus-4-5<br/>system: You are an optimization orchestrator."}}

        shell["GuardedShellTools<br/>in: command: str, path: str, content: str<br/>out: ShellResult | Match"]
        propose(["propose_improvements*<br/>in:  analysis: str<br/>out: list[Improvement]<br/>prompt: Propose candidate improvements based on the analysis."])
        implement(["implement_improvement*<br/>in:  candidate: Candidate<br/>out: None<br/>prompt: Implement the proposed improvement in agent source."])

        subgraph AnalyzerAgent["AnalyzerAgent · model: claude-haiku-4-5 · system: You are a trace analyzer. Identify failure patterns..."]
            analyze_trace(["analyze_trace*<br/>in:  trace_path: str<br/>out: str<br/>prompt: Analyze the trace and identify failure patterns."])
        end

        Orchestrator -->|dataset: Dataset| analyze_trace
        analyze_trace -->|analysis: str| propose
        propose -->|candidate: Candidate| implement
        propose -.-> shell
        implement -.-> shell
    ```

    `run` is invisible — pure `await`-sequence method, the diagram encodes what it builds.
    `Orchestrator` connects directly to `analyze_trace` (first step) with the input data label.
    Solid labeled chain shows exact data contracts between steps — the optimizer knows what breaks if types change.
    Every stochastic method (`propose`, `implement`) gets dashed arrows to all tools Orchestrator owns.

    ---

    **Example 5 — Types and Prompts appendix** (for PlannerAgent from Example 2):

    `AgentState` appears in every arrow label and node signature — the optimizer needs its fields
    to propose schema changes. `str`, `list` etc. are primitives and need no entry.

    ```markdown
    ## Types

    ### AgentState
    - query: str
    - plan: list
    - result: str

    ## Prompts

    ### PlannerAgent.create_plan
    You are a planner. Break the query into sub-steps.

    {state[query]}

    ### PlannerAgent.generate_final_answer
    Summarize {state[result]}
    ```

    ### Section 2 — Types

    Full definitions of every non-primitive custom type that appears in the diagram — in `in:`,
    `out:`, or arrow labels. Primitive types (`str`, `int`, `bool`, `float`, `list[str]`, etc.)
    are self-explanatory and do not need an entry. Include every `TypedDict`, `dataclass`,
    `Pydantic model`, or named type that the optimizer would need to understand in order to
    propose a schema change.

    ```markdown
    ## Types

    ### TypeName
    - field1: Type
    - field2: Type
    - field3: Type | None
    ```

    ### Section 3 — Prompts

    Full verbatim content of every prompt found in the codebase — system prompts, user prompts,
    prompt templates, and prompt-returning methods. This is the primary optimization target.

    ```markdown
    ## Prompts

    ### ClassName.method_name  (or  module.CONSTANT_NAME)
    <full prompt string or method body, verbatim>

    ### ClassName.other_method
    <full prompt string or method body, verbatim>
    ```

    Include:
    - Every prompt that is passed to an LLM that can be acted upon or modified by someone coding the agent.
    - A Tool descriptions subsection containing each exposed tool's complete model-visible
      description, including documented arguments and return/error guidance. Identify the callable
      and the source definition or registered schema; do not replace missing metadata with guesses.

    ---

    ## ETHOS.md — read first if it exists

    An `ETHOS.md` in the workspace is a durable contract written by the
    agent's author. When present, read it before any source file. It is authoritative on the scope of the agent.

    It helps discern what is agent-pertinent and what is not.
    If ETHOS.md is absent, infer all of the above from source code.

    ---

    ## Writing architecture.md

    1. Check for documentation (specs, readmes) and read it first if present. Understand the scope of the agent.
    2. Read the agent's source `.py` files, starting from the entrypoint, following imports. Use the Ethos's framework and harness to anchor what you're looking for.
    3. Apply the Scope rules above: include only agent components, tools, skills, and prompts. Do not include anything that's infrastructure around it, evaluation code, storage code, etc.
       Only include default paths. If a user has to change configs to use this path, it should not be included.
    4. Collect key imports, callable contracts, and model-visible tool descriptions from their
       source definitions or registered schemas. Write the diagram note from those facts.
    5. If the file already EXISTS (it is seeded from the ancestor for every non-baseline agent),
       edit it IN PLACE: apply only the minimal delta for the one change being documented and
       preserve everything else verbatim — same section order, Mermaid dialect, node-shape syntax,
       wording, and type-annotation style. Do **not** re-render or restyle unchanged content.
    6. Only when the file does NOT already exist, author it from scratch: write the diagram, then
       the Types section and prompts appendix (verbatim prompts and tool descriptions).

    """


@hidden
def _architecture_doc_codeact(max_iterations: int) -> CodeActConfig:
    """Bound one architecture-doc generation, which reads source through slow shell work."""
    return CodeActConfig(max_iterations=max_iterations, cell_timeout=3600.0)


# Keeps its own Evaluator rather than using ctx.evaluate: its smoke checks run against an
# artifact that is deliberately not yet a Candidate, and ctx.evaluate exists to associate a
# result with one. An internal check has nothing to associate and must not be recorded
# against the run.
class CodeEditBuilder(Agent, roles.Builder):
    """Create and modify agent source code as part of the optimization loop."""

    config_type = CodeEditBuilderConfig

    name = "code-edit"
    accepts = frozenset({CODE_CHANGE})
    remote_shell: RemoteShellTools

    def __init__(
        self,
        workspace: Path,
        config: CodeEditBuilderConfig | None = None,
        framework_skills_dirs: list[Path] | None = None,
        *,
        evaluator: Evaluator | None = None,
        dataset: Dataset | None = None,
        ethos: Path | None = None,
        source_path: str | None = None,
        entrypoint: str | None = None,
        **kwargs: Any,
    ):
        """Initialize the coder for the given workspace."""
        super().__init__(llm=kwargs.pop("llm", None) or get_component_model("code_edit_builder"), **kwargs)
        # Architecture extraction requires the same quality-oriented model as
        # the rest of the coding work.
        self._evaluator = evaluator
        self._dataset = dataset
        self._source_path = source_path
        self._entrypoint = entrypoint
        self._ethos = ethos
        self._config = config or CodeEditBuilderConfig()
        self._workspace_path = workspace.resolve()
        self.shell = GuardedShellTools(cwd=self._workspace_path)
        self.todos = TodoManager()
        self.context["file_match"] = Context(doc(Match), prefix=True)

        self.skills: SkillRegistry = SkillRegistry(self)
        for field_name in ("role", "name", "config_type", "accepts", "skills"):
            spec(type(self), field_name, hidden=True)
        load_framework_skills(self.skills, framework_skills_dirs or [])
        self.skills.register("ext.architecture_skill", ArchitectureSkill())
        # Attach the optimization-card index so candidate editing and verification
        # can consult the card matching change.optimization_type. Without
        # this, the CodeEditBuilder only sees the proposer's prose and the framework
        # skill -- the optimize cards never reach it (gitlab #148).
        self.optimize = Optimize(model_catalog_path=self._config.model_catalog_path)
        self.skills.register("ext.optimize", self.optimize)
        self.skills.activate(["ext.*"])
        skills_prompt = active_skills_prompt(self.skills)
        self.context["skills"] = Context(skills_prompt, prefix=True) if skills_prompt is not None else None
        self.context["shell_tools"] = Context(doc(GuardedShellTools, TaskShellTools, ShellResult), prefix=True)
        self.context["optimization_tools"] = Context(expr="doc(self.optimize)", prefix=True)
        self.context["task_shell_tools"] = Context(task_shell_context_documentation(), prefix=True)
        TokenBudgetSummarizer.install(
            self,
            config=TokenBudgetConfig(max_tokens=self._config.max_summary_tokens),
        )

    @hidden
    async def describe(self, artifact: Path) -> None:
        """Document the artifact's architecture, for the next round's proposal to read."""
        await self.create_architecture_doc(artifact, source_path=self._source_path, entrypoint=self._entrypoint)

    async def list_available_models(self) -> list[str]:
        """Return the curated model IDs allowed for agent-under-test mutations.

        Returns:
            list[str]: Model IDs from the configured Experimenter catalog.

        """
        catalog = self.optimize.models_and_configs.read_model_catalog(resolve_endpoints=False)
        return [model.model_id for model in catalog.models]

    @hidden
    async def build(self, ctx: BuilderContext, proposal: Proposal, *, generation: int) -> Candidate:
        """Implement *proposal*, verify it integrates, and commit the Candidate for it.

        Args:
            ctx: Reserve a working copy, commit the result — the only two verbs a Builder gets.
            proposal: What to change, and what to change it from.
            generation: Strategy-supplied grouping index, stamped onto the Candidate.

        Returns:
            Candidate: committed after bounded task-shell validation. An inconclusive final
                validation is logged and left to the full candidate evaluation.

        Raises:
            RuntimeError: if the CodeEditBuilder was constructed without an evaluator or dataset,
                or if no tasks are available for validation.
        """
        if self._evaluator is None or self._dataset is None:
            raise RuntimeError("CodeEditBuilder needs an evaluator and a dataset to verify a build; none were injected")
        change = CodeChange.model_validate(proposal.payload)
        fork = await ctx.fork(proposal)
        self.shell = GuardedShellTools(cwd=fork.workdir)
        remote_shell = RemoteShellTools(
            dataset=self._dataset,
            dependency_context=self._evaluator.dependency_context_for(self._dataset),
            candidate=fork.workdir,
        )
        self.remote_shell = remote_shell
        try:
            original_sources = self._python_source_snapshot(fork.workdir)
            await self.apply_change(
                fork.workdir,
                proposal.description,
                change,
                self._ethos,
                max_primary_change_units=self._config.max_primary_change_units,
            )
            tasks = self._verification_tasks_for_change(change, self._dataset, ancestor=proposal.ancestor)
            await self.verify_change(
                fork.workdir, proposal.description, change, tasks, original_sources=original_sources
            )

            # Seeded only now, after the change is final: during editing the ancestor's
            # architecture doc would describe an agent that no longer exists, and the fork
            # deliberately leaves it out for that reason. Here it becomes the base to edit.
            if fork.upstream is not None:
                upstream_doc = fork.upstream / "architecture.md"
                own_doc = fork.workdir / "architecture.md"
                if upstream_doc.exists() and not own_doc.exists():
                    shutil.copy2(upstream_doc, own_doc)
            await self.describe(fork.workdir)
            candidate = await ctx.commit_candidate(proposal=proposal, artifact=fork.workdir, generation=generation)
        except BaseException:
            try:
                await _close_remote_shell(remote_shell)
            except BaseException:
                pass
            raise
        await _close_remote_shell(remote_shell)
        return candidate

    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=50, cell_timeout=3600.0)))
    async def apply_change(
        self,
        workdir: Path,
        optimization: str,
        change: CodeChange,
        ethos: Path | None = None,
        max_primary_change_units: int | None = None,
    ) -> None:
        """Apply the ONE change described by `optimization`.

        Args:
        - workdir (Path): the agent directory to modify. Every file you touch is under here.
        - optimization (str): graph-level description of the change to make.
        - change (CodeChange): why this change was proposed — `change.root_cause` is the
          diagnosed reason the agent underperforms, `change.optimization_type` says which
          optimization card covers it, and `change.task_ids` are the tasks that exercise it.
        - ethos (Path | None): authoritative agent contract. When present, read it before
          editing to understand the intended domain boundary. It is design context, not
          evaluation evidence; do not invent requirements that traces do not demonstrate.
        - max_primary_change_units (int | None): optional limit on cohesive capability changes.
          A capability includes its supporting methods, modules, tests, imports, registration,
          call-site wiring, and agent-facing text. None imposes no numeric size limit.

        ## Pre-staged destination — DO NOT re-copy from the ancestor
        {workdir} has ALREADY been populated with a copy of the ancestor's source files
        (everything except ``architecture.md``, which describes the ancestor and is
        re-seeded and rewritten after you are done). Runtime harness files are inherited
        when present but are not part of the agent behavior being optimized.
        Open and modify files in place. You do NOT need to copy anything in.

        ## Required reading before editing
        - The framework skill — how to write agents in the target framework (NeMo OO, LangChain, etc.).
        - The optimization card for this change. The `<optimization_tools>` context
          contains the decision tree mapping optimization types to named lever cards. Find the
          lever that covers `change.optimization_type` (for example, `add_concrete_method`
          maps to the `topology` lever), then print and read that card with
          `print(doc(self.optimize.topology))`. The card lists approved approaches,
          code examples, and success criteria.
        - The target tasks and their authoritative evidence. Before designing or writing
          the implementation, attach the tasks named by `change.task_ids` with
          `task_shell = await self.remote_shell.attach(task_id)`. Read each task's instruction,
          then inspect the task-visible documentation, relevant schemas, and representative
          data needed to understand the diagnosed behavior. The instruction alone is not
          sufficient evidence. When reads across task shells are independent, issue their
          `task_shell.run(...)` calls concurrently with `asyncio.gather`. Starting a task
          shell is expensive and time-consuming, so reuse each shell for the complete
          inspection and close it once that inspection is complete. Open a replacement only
          when the next check deliberately requires an untouched snapshot.

        Complete evidence gathering before the first source edit. Implement a cohesive repair
        of the diagnosed behavior. Choose module and class boundaries for clarity; supporting
        methods, shared data loading, caching, tests, and integration changes are allowed.
        Align tool descriptions and prompts with capability changes so the agent can use them.
        Do not add unrelated fixes or speculative features. If `max_primary_change_units` is
        set, count cohesive capabilities, not their individual functions, files, or tests.
        An `add_tool` change may introduce a cohesive collection of tools sharing state and
        helpers.

        Implement that bounded unit as production-quality agent code. When stable documented
        rules can be expressed deterministically, encode them in the method or tool itself;
        do not merely move those rules into a new LLM prompt or docstring. Keep task-instance
        values out of the code.
        Add focused behavioral tests in `candidate_tests/test_*.py`, using synthetic fixtures
        and boundary cases. These are candidate-owned unit tests, separate from protected
        benchmark verifier tests such as /tests. Do not read or change benchmark tests.
        Format changed Python files with Ruff and fix its E4/E7/E9/F lint findings. Run the
        candidate tests with pytest in the candidate's locked uv environment. The orchestrator
        independently checks formatting, lint, and tests and blocks promotion on failure.
        ## Constraints
        - Make one coherent change matching `optimization`, addressing
          `change.root_cause`. When `change.shared_contract` is present, implement that
          complete contract and exercise every mechanism in
          `change.supporting_root_causes`; do not broaden beyond it.
        - Do not introduce exceptions, non-zero process exits, or withheld answers as an
          agent design pattern for rejecting uncertain plans or low-confidence results.
          The agent must complete and return its best available result; leave answer
          quality to evaluation. Reserve failures for genuinely unrecoverable runtime or
          infrastructure conditions.
        - Do not hardcode benchmark knowledge as keyword triggers, lookup tables, branches on
          task-specific strings or IDs, observed task inputs, or expected answers. Examples are
          allowed and encouraged in skills, injected context, and prompts when they make a
          general procedure, applicability condition, or boundary case concrete. Prefer small
          representative and contrasting examples. Each example must illustrate a general rule,
          not replace it or create special-case behavior for a known task.
        - NEVER read from, copy from, or overwrite files in any OTHER agent directory.
          {workdir} is yours; its sibling directories belong to other candidates and the
          pre-staged files inside it are the only source you should edit.
        - VERIFY INTEGRATION: In the integration test, check traces to confirm new code is actually
          called by the agent. Code that exists but isn't invoked is useless.
        - If the change involves editing an LLM model id, call
          `models = await self.list_available_models()` first and pick one of the
          returned ids. Do NOT invent or abbreviate model ids.
        """
        ...

    @hidden
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=50, cell_timeout=3600.0)))
    async def _refine_subproblem_with_scripts(
        self,
        workdir: Path,
        optimization: str,
        change: CodeChange,
        tasks: Sequence[Task],
        *,
        validation_pass: int,
        can_repair: bool,
        max_primary_change_units: int | None,
        quality_feedback: str | None = None,
    ) -> bool:  # pyright: ignore[reportReturnType]
        """Validate one fixed target-plus-regression scope through task shells.

        Use `optimization`, `change.root_cause`, and the matching optimization card to
        identify the one coherent behavior that should change. Read the affected source
        and confirm that the change is wired into the real path without broadening to
        unrelated failures.

        If `quality_feedback` contains a failing code-quality check, repair that concrete
        issue and return False without starting expensive task-shell runs. Add or update
        candidate-owned tests under `candidate_tests/` as needed. Never alter protected
        benchmark verifier tests. The orchestrator reruns its checks after each repair.

        Prefer focused scripts, existing unit tests, or direct calls to the changed method
        or tool. Iterate on those cheap checks until the isolated behavior is sound. For
        live task state, attach each relevant task with
        `task_shell = await self.remote_shell.attach(task_id)`, inspect it with
        `await task_shell.run(...)`, and close it once the complete inspection is done.
        Starting a task shell is expensive and time-consuming; open a replacement only when
        the next check deliberately requires an untouched snapshot. Task shells are independent
        snapshots: when checks do not depend on one another, run their `task_shell.run(...)`
        calls concurrently with `asyncio.gather`. Keep calls sequential when one consumes
        another's output or mutates state needed by the next call, and never issue concurrent
        stateful commands against the same task shell. Make durable edits only through
        `self.shell` in `workdir`; task-shell edits are disposable snapshots.

        `tasks` is fixed for every pass. Its entries whose ids occur in `change.task_ids`
        are target tasks; the remainder are ancestor-passing regression controls. Run the
        full candidate entrypoint in every supplied task shell. For EVERY task, separately
        inspect (1) the final output or answer artifact and (2) the complete execution
        trajectory. Reviewing only tool-call counts, exceptions, exit status, or the presence
        of the new code is insufficient. Check that the output is present, follows the requested
        schema, and is supported by the task evidence. Check the trajectory for ignored
        instructions, failed or repeated calls, validation errors, empty model responses, and
        whether the changed unit actually influenced the answer. `task_shell.run()` has an
        1800-second command default; the Harbor inspection session has its own deadline.
        Do not replace it with a short timeout. Keep each task shell open for all checks
        on that unchanged candidate snapshot, then close it.

        Inspect the source diff for a cohesive repair before deciding readiness. Supporting
        methods, modules, tests, shared data loading, caching, wiring, and agent-facing text
        belong to their capability. When `max_primary_change_units` is set, enforce it on
        cohesive capabilities rather than individual functions or files. Exclude unrelated
        fixes and speculative features; preserve sensible module boundaries.

        For target tasks, establish that the change is wired into the execution path and
        addresses `change.root_cause`. For regression controls, check only for a new runtime
        failure or a task-contract violation plausibly caused by this change. Do not repair an
        unrelated task failure or chase reward perfection.

        Treat a non-zero exit deliberately introduced by the candidate as a concrete defect.
        A bridge, sandbox, or other infrastructure failure is inconclusive rather than evidence
        for a candidate edit.

        Make durable edits only through `self.shell` in `workdir`; task-shell edits are
        disposable. If `can_repair` is true and you make one concrete, in-scope repair,
        return False so the
        deterministic orchestrator can attach fresh snapshots and re-run this same fixed
        scope. Make at most one repair in this pass. If `can_repair` is false, this pass is
        read-only: do not edit the candidate and return True after completing validation.
        If no repair is needed, return True. Do not start a separate evaluator run.
        """
        ...

    @hidden
    def _python_source_snapshot(self, workdir: Path) -> dict[str, bytes]:
        """Return Python source contents without environments or runtime caches."""
        excluded_directories = {".git", ".venv", ".runtime-cache", "__pycache__", "node_modules", "venv"}
        sources: dict[str, bytes] = {}
        for directory, directories, filenames in workdir.walk():
            directories[:] = [name for name in directories if name not in excluded_directories]
            for filename in filenames:
                path = directory / filename
                if path.suffix == ".py" and not path.is_symlink():
                    sources[path.relative_to(workdir).as_posix()] = path.read_bytes()
        return sources

    @hidden
    async def _check_candidate_quality(
        self,
        workdir: Path,
        original_sources: dict[str, bytes],
    ) -> str | None:
        """Return blocking diagnostics for changed Python files and candidate-owned tests.

        Checks use optimizer-owned Ruff settings and run tests in the candidate's
        locked dependency environment. Benchmark verifier tests are never selected.
        """
        test_directory = "candidate_tests"
        sources = self._python_source_snapshot(workdir)
        changed = sorted(
            name for name in sources.keys() | original_sources.keys() if original_sources.get(name) != sources.get(name)
        )
        if not changed:
            return None
        tests = sorted(
            name for name in sources if Path(name).parts[0] == test_directory and Path(name).name.startswith("test_")
        )
        if not tests:
            return f"Add focused test_*.py tests under {test_directory}/ for the changed behavior before promotion."

        files = [str(workdir / name) for name in changed if name in sources] or [str(workdir / name) for name in tests]
        ruff = [str(find_ruff_bin())]
        commands = [
            [*ruff, "format", "--check", "--isolated", "--line-length", "120", *files],
            [*ruff, "check", "--isolated", "--select", "E4,E7,E9,F", *files],
            [
                "uv",
                "run",
                "--project",
                str(workdir),
                "--frozen",
                "--with",
                "pytest==9.1.1",
                "python",
                "-m",
                "pytest",
                "-q",
                "-c",
                "/dev/null",
                "-o",
                f"pythonpath={workdir}",
                "--confcutdir",
                str(workdir / test_directory),
                str(workdir / test_directory),
            ],
        ]
        for arguments in commands:
            command = shlex.join(arguments)
            result = await self.shell.run(command, timeout=300.0)
            if not result.success:
                return f"Code-quality check failed: {command}\n{result.stdout[-6000:]}\n{result.stderr[-6000:]}"
        return None

    @hidden
    async def verify_change(
        self,
        workdir: Path,
        optimization: str,
        change: CodeChange,
        tasks: Sequence[Task],
        *,
        original_sources: dict[str, bytes] | None = None,
    ) -> None:
        """Run bounded task-shell validation and repair for one candidate change."""
        original_sources = original_sources or {}

        for review_index in range(self._config.max_fix_attempts + 1):
            can_repair = review_index < self._config.max_fix_attempts
            quality_feedback = await self._check_candidate_quality(workdir, original_sources)
            if quality_feedback is not None and not can_repair:
                raise RuntimeError(f"Candidate {workdir.name} failed mandatory code-quality checks: {quality_feedback}")
            ready_for_promotion = await self._refine_subproblem_with_scripts(
                workdir,
                optimization,
                change,
                tasks,
                validation_pass=review_index + 1,
                can_repair=can_repair,
                max_primary_change_units=self._config.max_primary_change_units,
                quality_feedback=quality_feedback,
            )
            if ready_for_promotion or not can_repair:
                final_feedback = await self._check_candidate_quality(workdir, original_sources)
                if final_feedback is not None:
                    if can_repair:
                        continue
                    raise RuntimeError(
                        f"Candidate {workdir.name} failed mandatory code-quality checks: {final_feedback}"
                    )
                if ready_for_promotion:
                    return
                logger.warning(
                    f"Promoting {workdir.name} after final task-shell validation remained inconclusive; "
                    "full candidate evaluation will determine acceptance"
                )
                return

    def _verification_tasks_for_change(
        self,
        change: CodeChange,
        dataset: Dataset,
        *,
        ancestor: str | None,
    ) -> list[Task]:
        """Select target tasks plus ancestor-passing, non-target regression controls."""
        all_tasks = list(dataset.list_tasks())
        if not all_tasks:
            raise RuntimeError("CodeEditBuilder needs at least one task to verify a build")

        available = {task.id: task for task in all_tasks}
        targets = [available[task_id] for task_id in change.task_ids if task_id in available]
        if not targets:
            return all_tasks[:2]

        target_ids = {task.id for task in targets}
        passing_ids = self._ancestor_passing_task_ids(ancestor)
        regression_controls = [task for task in all_tasks if task.id not in target_ids and task.id in passing_ids][:2]
        return [*targets, *regression_controls]

    def _ancestor_passing_task_ids(self, ancestor: str | None) -> set[str]:
        """Return train task ids that the ancestor completed without evaluator errors."""
        if ancestor is None:
            return set()
        candidate_path = self._workspace_path / "eval-and-optimize" / "candidates" / f"{ancestor}.json"
        if not candidate_path.is_file():
            return set()
        try:
            candidate = Candidate.model_validate_json(candidate_path.read_text(encoding="utf-8"))
        except ValueError:
            return set()
        return {
            trial.task_id
            for trial in candidate.rewards["train"].trials
            if trial.error is None and trial.status == "completed"
        }

    @hidden
    async def run_pyright(self, workdir: Path) -> str:
        """Run pyright on the agent's directory and return diagnostic lines.

        Args:
            workdir: The agent directory to check.

        Returns:
            str: newline-separated error and warning lines, or an empty string
                if pyright reports no issues.

        """
        r = await self.shell.run(f"pyright --outputjson {shlex.quote(str(workdir))} 2>/dev/null || true")
        output = (r.stdout or "").strip()
        try:
            data = json.loads(output)
            diags = data.get("generalDiagnostics", [])
            if not diags:
                return ""
            lines = []
            for d in diags:
                if d.get("severity") in ("error", "warning"):
                    file_ = d.get("file", "")
                    rule = d.get("rule", "")
                    msg = d.get("message", "")
                    rng = d.get("range", {}).get("start", {})
                    line_no = rng.get("line", "?")
                    lines.append(f"{file_}:{line_no}: {d['severity']}: {msg} ({rule})")
            return "\n".join(lines)
        except Exception:
            return output

    @hidden
    async def create_architecture_doc(
        self, workdir: Path, source_path: str | None = None, entrypoint: str | None = None
    ) -> None:
        """Update (or, only if absent, create) architecture.md for the given agent.

        Args:
            workdir: The agent directory to document.
            source_path: Directory holding the agent source, relative to the agent directory.
            entrypoint: File the evaluation harness invokes, relative to the agent directory.

        """
        # A @strategy config is fixed when the class is defined, but how many iterations
        # documenting an agent takes scales with the source this builder was handed.
        codeact = _architecture_doc_codeact(self._config.max_architecture_doc_iterations)
        await self._create_architecture_doc(
            workdir,
            source_path=source_path,
            entrypoint=entrypoint,
            _strategy=CodeActStrategy(config=codeact),  # ty: ignore[unknown-argument]
        )

    @strategy(
        CodeActStrategy(config=_architecture_doc_codeact(CodeEditBuilderConfig().max_architecture_doc_iterations)),
    )
    async def _create_architecture_doc(
        self, workdir: Path, source_path: str | None = None, entrypoint: str | None = None
    ) -> None:
        """Update (or, only if absent, create) architecture.md for the given agent.

        Args:
        - workdir (Path): the agent directory to document. Its architecture.md is at {workdir}/architecture.md
        - source_path (str | None): directory containing the agent source code, relative to the
          agent directory (e.g. "app/"). Read .py files from here when following imports.
          When absent, infer the source root from ETHOS.md or the directory structure.
        - entrypoint (str | None): the file that the evaluation harness invokes to run the agent,
          relative to the agent directory (e.g. "harbor/runner.py"). Start reading here to
          determine the call chain and identify the default execution path before reading
          source_path. When absent, infer from ETHOS.md or the directory structure.

        Load the agent-architecture skill and use it to document the agent.

        ## Edit in place — do NOT regenerate from scratch
        For any candidate with an ancestor, the framework has ALREADY seeded
        {workdir}/architecture.md with a
        byte-for-byte copy of the ancestor's architecture.md. Open the existing file and edit it
        in place to reflect the FINAL state of the candidate source (after all automated repairs),
        not just its originally declared change. Compare the final source against the ancestor and
        capture every resulting difference — nodes, edges, prompts, tool descriptions, and type definitions — as a
        MINIMAL, targeted delta:

        - Preserve the existing document verbatim wherever the code did not change — same section
          order and headings, same Mermaid dialect and node-shape syntax, same wording, spacing,
          and type-annotation style. Do NOT restyle, reflow, re-title, re-render, or "improve" any
          part the change did not touch.
        - Edit ONLY the lines the final source differs from the ancestor: a node added/removed/
          modified, an edge rerouted, an affected custom type definition, or a prompt/tool description that
          changed. If a node or type was already drawn a certain way in the ancestor's file, keep
          drawing it that way.
        - A reviewer diffing this file against the ancestor's must see only the real architectural
          delta. Spurious formatting churn (different Mermaid dialect, added prose, re-cased type
          names, reordered sections) hides the actual change and is a defect.

        ## Steps

        1. Read the entrypoint {entrypoint} to identify the default execution path — which feature
           flag value is default, which if/else branch runs in production. The entrypoint itself
           is infrastructure and must NOT appear in the diagram. Use it only to determine scope.
           Then read source files under {source_path}, following only imports reachable from the
           default path. If entrypoint is None, infer it from ETHOS.md or the directory.
           Apply the scope rules from the architecture skill:
           include only agent components (agents, stochastic methods, deterministic methods, tools),
           exclude the entrypoint/harness itself, evaluation code, test data, and infrastructure.

        2. Diff your understanding of the current source against the EXISTING architecture.md and
           apply the minimal edit that brings it up to date. Pay special attention to prompt strings
           and tool descriptions (Section 3): copy them verbatim from source definitions or the
           registered tool schema, not call sites. Tool nodes include a short description excerpt
           alongside their input/output contract. A reader must understand what the LLM is asked
           to do and how its tools are described without opening any source file. Keep the document
           factual; distinguish enforced contracts from prompt guidance and omit inferred guarantees.

        3. ONLY if architecture.md does not already exist (e.g. a baseline agent with no ancestor),
           author it from scratch using the node shapes and arrow conventions from the architecture
           skill exactly:
           - Agent hexagon {{}} for each agent
           - Stochastic method stadium ([]) with * suffix for every method that calls an LLM
           - Deterministic method rectangle [] for methods with real logic but no LLM
           - Dashed arrows -.-> for LLM-decided calls; solid arrows --> for code-enforced calls
           - Labeled solid arrows -->|param: Type| next showing data contracts
           - Section 2: Types — definitions of all non-primitive custom types used in the diagram
           - Section 3: Prompts — verbatim prompt strings the LLM will read (instruction sentences,
             role descriptions, template content). Copy from source definitions, not call sites.
             Include a Tool descriptions subsection with the complete model-visible description
             of each exposed tool, its callable name, and the source or registered schema used.
        """
        ...
