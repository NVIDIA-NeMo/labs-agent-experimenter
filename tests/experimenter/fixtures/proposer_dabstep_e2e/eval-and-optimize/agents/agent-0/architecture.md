<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Architecture

```mermaid
flowchart TD
    DABstepAgent{{"DABstepAgent<br/>model: openai/nvidia/nvidia/nemotron-3-ultra<br/>system: Investigate the local corpus and save a single answer to the..."}}

    shell["ShellTools<br/>in: command: str, path: str, content: str<br/>out: ShellResult | Match"]
    solve(["solve*<br/>in:  instruction: str<br/>out: str<br/>prompt: Solve the supplied DABstep task. Work directly in the task..."])
    write_answer["write_answer<br/>in:  answer: str<br/>out: None"]

    DABstepAgent -->|instruction: str| solve
    solve -.-> shell
    solve -.-> write_answer
```

## Types

## Prompts

### DABstepAgent
Investigate the local corpus and save a single answer to the required path.

### DABstepAgent.solve
Solve the supplied DABstep task.

Work directly in the task container. Inspect `/workdir/data/` and its
documentation with the available shell and file tools, perform any
necessary analysis, and write only the requested final answer to
`/workdir/answer.txt`. Never inspect or run `/tests`.

### DABstepAgent.write_answer
Write the answer to the required path.
