<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimenter skills

The standalone package exposes its bundled skills through
`experimenter.skills.skills_dir()`:

- `experimenter/` guides source or harness improvement against explicit
  training and validation datasets.
- `terminator/` provides internal guidance for the qualitative stopping check.
- `experimenter-codex-setup/` prepares a run that the user's own Codex session
  drives (`experimenter codex prepare`, `serve`, `start`).
- `experimenter-codex/` is that run's optimization loop. `experimenter codex
  prepare` installs it into the run's private HOME; it runs only inside
  the session `experimenter codex start` opens.

Read the relevant `SKILL.md` directly in a coding-agent session. Framework guidance
is bundled separately under the package's framework-skill assets.
