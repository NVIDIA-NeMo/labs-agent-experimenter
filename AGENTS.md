<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimenter development

Experimenter optimizes existing agent source against explicit training and
validation datasets. Its runtime, model clients, evaluation contracts, traces,
and experiment records are owned by this package.

For an agent-improvement run, read
`src/experimenter/skills/experimenter/SKILL.md` and follow its preparation,
preflight, execution, and verification steps. For OpenShell or live smoke checks,
follow the README and `benchmarks/smoke/README.md`. Verify external prerequisites
before running; surface failures rather than skipping a required step.

To run the loop in the user's own Codex session instead (no OpenShell, no optimizer
endpoints), read `src/experimenter/skills/experimenter-codex-setup/SKILL.md` and follow
it: it walks the user through the README's "Alternative: run the loop in your own Codex
session".

## Implementation rules

- Use uv exclusively for dependency management and Python execution.
- Preserve dataset/task order, model generation settings, rewards, cache identity,
  checkpoint/resume, and publication behavior during maintenance.
- Use concrete type hints and regular type imports. Prefer implicit namespace
  packages; do not add `__init__.py` files.
- Keep changes in focused commits and use `git commit -s` for DCO sign-off.
- Keep credentials out of source, profiles, artifacts, logs, and commit messages.

## Checks

From this project directory:

```bash
uv sync --frozen --all-packages
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen ty check src
uv run --frozen pytest tests
node --test tests/dashboard-*.test.cjs
uv run --frozen pre-commit run -a
```

The default test selection is hermetic. Live model, Docker, and OpenShell suites
are opt-in; use the documented smoke procedure and a disposable environment.
