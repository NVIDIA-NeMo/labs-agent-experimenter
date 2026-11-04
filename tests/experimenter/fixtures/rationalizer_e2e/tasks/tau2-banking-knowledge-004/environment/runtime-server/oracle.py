# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay expected actions inside the tau2 sidecar for Harbor's oracle."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

CONFIG_PATH = Path("/app/task_config.json")
STATE_PATH = Path("/logs/agent/tau3_runtime_state.json")


def get_constructor(domain, config, task):
    if domain in {"airline", "retail"}:
        module = importlib.import_module(f"tau2.domains.{domain}.environment")
        return module.get_environment, {}
    if domain == "telecom":
        module = importlib.import_module("tau2.domains.telecom.environment")
        return module.get_environment_manual_policy, {}
    if domain == "banking_knowledge":
        module = importlib.import_module("tau2.domains.banking_knowledge.environment")
        return module.get_environment, {
            "retrieval_variant": config.get("retrieval_variant") or "bm25",
            "task": task,
        }
    raise ValueError(f"Unsupported domain: {domain}")


def main():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    domain = config["domain"]
    Task = importlib.import_module("tau2.data_model.tasks").Task
    EnvFunctionCall = importlib.import_module("tau2.data_model.tasks").EnvFunctionCall  # noqa: F841
    ToolCall = importlib.import_module("tau2.data_model.message").ToolCall
    AssistantMessage = importlib.import_module("tau2.data_model.message").AssistantMessage
    UserMessage = importlib.import_module("tau2.data_model.message").UserMessage

    task = Task.model_validate(config["task"])
    constructor, kwargs = get_constructor(domain, config, task)
    environment = constructor(solo_mode=False, **kwargs)
    initial_state = task.initial_state
    initialization_data = initial_state.initialization_data if initial_state else None
    initialization_actions = initial_state.initialization_actions if initial_state else None
    message_history = list(initial_state.message_history or []) if initial_state else []
    environment.set_state(
        initialization_data=initialization_data,
        initialization_actions=initialization_actions,
        message_history=message_history,
    )

    messages = list(message_history)
    criteria = task.evaluation_criteria
    actions = criteria.actions or [] if criteria else []
    for index, action in enumerate(actions):
        requestor = getattr(action, "requestor", None) or "assistant"
        tool_call = ToolCall(
            id=f"oracle_{index}",
            name=action.name,
            arguments=action.arguments or {},
            requestor=requestor,
        )
        message_type = UserMessage if requestor == "user" else AssistantMessage
        messages.append(message_type(role=requestor, content=None, tool_calls=[tool_call]))
        messages.append(environment.get_response(tool_call))
        environment.sync_tools()

    communicate_info = criteria.communicate_info or [] if criteria else []
    messages.extend(AssistantMessage(role="assistant", content=str(info)) for info in communicate_info)
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(
        json.dumps(
            {
                "domain": domain,
                "task_id": str(task.id),
                "termination_reason": "agent_stop",
                "bootstrap_complete": True,
                "start_tool_called": True,
                "messages": [message.model_dump(mode="json") for message in messages],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
