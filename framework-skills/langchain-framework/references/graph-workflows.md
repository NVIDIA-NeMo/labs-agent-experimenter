<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Building graph workflows with LangChain and LangGraph

Use LangChain models, prompts, and tools inside LangGraph nodes. `create_agent`
already returns a compiled LangGraph agent: keep it for a standard model/tool
loop. Build a `StateGraph` when the application needs explicit stages, conditional
branches, domain state, or its own termination rules. A framework switch alone
does not remove execution limits.

## Design the execution contract

Identify the input, required output artifact or result, discrete work stages, and
the condition that ends each branch. Define a typed state containing the values
nodes must share. Keep models, clients, and runtime dependencies outside persisted
state unless they are deliberately serializable.

Nodes return partial update dictionaries. Ordinary fields are overwritten;
accumulating fields need a reducer. Use `MessagesState` or `add_messages` for
conversation history. When parallel nodes update the same key, define the merge
rule explicitly; see [state and parallelism](langgraph-fundamentals.md).

## A complete staged workflow

This model-free example demonstrates state updates, conditional routing, and an
exit on each branch. Replace the node bodies with the application's actual work.

```python
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict, total=False):
    text: str
    normalized: str
    result: str


def normalize(state: WorkflowState) -> WorkflowState:
    return {"normalized": state["text"].strip()}


def route(state: WorkflowState) -> Literal["process", "empty"]:
    return "process" if state["normalized"] else "empty"


def process(state: WorkflowState) -> WorkflowState:
    return {"result": state["normalized"].upper()}


def empty(state: WorkflowState) -> WorkflowState:
    return {"result": "No input supplied"}


builder = StateGraph(WorkflowState)
builder.add_node("normalize", normalize)
builder.add_node("process", process)
builder.add_node("empty", empty)
builder.add_edge(START, "normalize")
builder.add_conditional_edges("normalize", route)
builder.add_edge("process", END)
builder.add_edge("empty", END)
workflow = builder.compile()

assert workflow.invoke({"text": "  hello  "})["result"] == "HELLO"
assert workflow.invoke({"text": "  "})["result"] == "No input supplied"
```

Use async nodes and `await workflow.ainvoke(...)` for async model or I/O calls.
Prefer a single model invocation or LCEL chain when there is no meaningful graph
state or control flow to manage.

## A complete model/tool loop

Binding tools to a model only enables tool-call generation. Tool calls must also
be executed and their results returned to the model. A graph that always connects
the model directly to `END` does not implement that loop.

```python
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def build_tool_workflow(model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    model_with_tools = model.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
        response = await model_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile()
```

With configured model and tool instances, call
`await workflow.ainvoke({"messages": [{"role": "user", "content": question}]},
config={"recursion_limit": 500})`. `tools_condition` ends the graph when the model
returns an answer without tool calls. Keep the application's system prompt and
model generation settings when replacing an existing agent loop.

## Limits, failures, and verification

- Pass `recursion_limit` in invocation config, not to `compile()` and not inside
  `configurable`. LangGraph requires a positive integer. The limit counts graph
  super-steps; it is distinct from a model-call budget and a task timeout. A
  model/tool cycle generally spans more than one step. DABstep uses 500 steps.
- Give custom loops an explicit exit condition. Handle `GraphRecursionError` as
  a failure or an explicitly marked partial result; do not report completion if
  the required answer artifact was never produced.
- Preserve useful traces on failure: flush tracing in `finally`, retain process
  stdout/stderr, and surface missing or malformed trace artifacts. Do not turn
  tracing failures into apparently valid zero token counts.
- Retry transient I/O only when the operation is safe to repeat. For persistence,
  resume, or human approval, consult the dedicated references rather than adding
  a checkpointer or approval flow to every graph.
- Test each routing branch, state accumulation, tool execution and result
  propagation, termination, and required output. Use deterministic nodes or a
  fake model for hermetic tests; verify that the configured step budget supports
  the intended workflow length. Check dependency versions in the project's lock.

Official references: [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents),
[LangGraph graph API and recursion limits](https://docs.langchain.com/oss/python/langgraph/graph-api),
and [LangGraph tool execution](https://docs.langchain.com/oss/python/langgraph/workflows-agents).
