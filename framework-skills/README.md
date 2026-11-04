<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Framework skill provenance

The supplied NOOA benchmark baselines declare their guidance in `baseline.yaml`.
The local contract carries it through the existing sandbox manifest. Codex control
installs each declared directory as a native skill under `~/.agents/skills`;
regular Experimenter passes it to the existing framework-skill loader.

The 15 `context-blocks`, `nooa-*` (except the separate `nooa` directory), and
`refine-agent-prompt` skills come from
[NOOA revision 54fe49c1d2360643439c287e9a25d9bf3178df2e](https://github.com/NVIDIA-NeMo/labs-OO-Agents/tree/54fe49c1d2360643439c287e9a25d9bf3178df2e/skills),
the production baselines’ pinned dependency. These are the 13 skills the NOOA baselines
originally declared, plus the model-configuration and media
skills referenced by the matching authoring guide. The smoke agent and its task
image use that same pinned revision.

Vendored skill files preserve upstream headers. Local adaptations: correction of
the self-extending example’s nonexistent `ShellTools.write/edit` to `write_file/replace`, and a benchmark
constraint note in the authoring skill. Upstream source-relative documentation
links require the corresponding NOOA checkout; the skill directories themselves
are bundled and available offline.

When optimizing a benchmark, preserve its configured model, inference endpoint,
credentials mechanism, locked dependencies, and trace outputs. Examples illustrate
framework APIs; they do not authorize replacing run settings. Inspect the installed
NOOA version before using an API that the candidate does not already use.

The separate `nooa/` skill describes the newer Experimenter development runtime.
It is not selected for these pinned baseline agents.
