<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing

Contributions are currently limited to the NeMo Agent Experimenter team
(`@NVIDIA-NeMo/labs_agent_experimenter_team`). This contribution policy does not
configure repository access permissions. Fork contributions are not supported
during this restricted phase.

Keep contributions focused and reviewable. For a substantial change, discuss the
design in an issue before implementing it.

## Developer Certificate of Origin

Contributors must agree to the [Developer Certificate of Origin (DCO)](https://developercertificate.org/),
which certifies that they have the right to submit their contribution under the
project's license. Sign off every commit:

```bash
git commit -s
```

Git adds a line using your configured name and email:

```text
Signed-off-by: Jane Smith <jane.smith@example.com>
```

DCO sign-off is separate from cryptographic commit signing. Contributions are
licensed under [Apache License 2.0](LICENSE).

The DCO check skips merge commits, so GitHub's **Update branch** button keeps a
pull request's checks passing. Prefer **Update with rebase** from that button's
menu, or `git pull --rebase origin main`, to keep the branch history linear.

## Contribution workflow

1. Create a branch in this repository. Do not commit or push directly to `main`.
2. Make the change and add or update tests where appropriate.
3. Run the relevant checks below and sign off each commit.
4. Open a pull request against `main` describing the problem, the change, and its validation.
5. Address review feedback and check failures, and obtain approval from another
   team member before merging. `.github/CODEOWNERS` assigns the team to every file.

## Development setup

From this project directory:

```bash
uv sync --frozen --all-packages
uv run --frozen pytest tests
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen ty check src
node --test tests/dashboard-*.test.cjs
uv run --frozen pre-commit run -a
```

Tests that need live model or Docker/OpenShell execution are opt-in. Follow
[Smoke benchmark](benchmarks/smoke/README.md) for those checks. For benchmark submissions, follow
[Run a benchmark](docs/run-a-benchmark.md).


## What to preserve

Maintenance must preserve dataset/task order, generation settings, reward
semantics, cache identity, checkpoints, resume, and publication behavior. Treat
prompt and model-setting changes as behavior changes and record them explicitly.
Use concrete type hints and regular imports. Prefer implicit namespace packages;
do not add `__init__.py` files. Give new files NVIDIA copyright and Apache-2.0
SPDX headers. Keep credentials out of source, fixtures, artifacts, and logs.

## Choose the relevant verification

The default tests are hermetic. Use deterministic contract tests for changed
behavior and run the affected dashboard suites for result/visualization changes.
Do not turn a live model result into a claim of deterministic parity. For live
smoke checks, follow [Smoke benchmark](benchmarks/smoke/README.md) and
[OpenShell setup](docs/sandboxing.md#openshell-setup) in a disposable
environment; verify prerequisites before running.

For documentation, validate examples against the CLI and component schemas, check
relative links, and inspect rendered figures. Base result figures on the records linked in
[Experimental setup](docs/experimental-setup.md); do not edit
recorded scores or hand-patch generated SVGs.

## Submit a reviewable change

Explain the concrete problem, resulting behavior, validation, and material
limitations. Keep unrelated refactors and benchmark result changes in separate
commits. For new components, document inputs, outputs, configuration, artifact
behavior, and meaningful failure cases alongside the implementation.
