<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- GENERATED from `src/experimenter/experimenter/components/coder.py` by tests/codex_skill/test_role_texts.py; do not edit. -->

# Architecture documentation

Guide to writing architecture documentation for an agent.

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

    Use `<br/>` for line breaks inside node labels — `
` is not valid Mermaid syntax.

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

# Writing it for a candidate

Update (or, only if absent, create) architecture.md for the given agent.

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
