<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Sandboxing

Experimenter builds and executes model-generated source changes. Choose an execution boundary before running the search, and keep train evidence separate from the held-out data used to assess those changes.

The optimizer needs enough access to inspect the agent, edit its source, and execute candidate code. Unrestricted access also gives it ways to change unrelated host files, search the internet for answers, read held-out tasks, or tamper with evaluation code. Those shortcuts can inflate scores without producing an agent that generalizes. Restrict filesystem and network access, keep evaluation code outside the optimizer's writable workspace, and provide only the task evidence appropriate to the current phase. Isolation protects the host; controlling access to held-out data protects the experiment's validity.

## Execution boundaries

**Harbor provides task isolation; OpenShell provides optimizer isolation.** Task agents execute in Harbor-managed containers, including when the optimizer runs inside OpenShell.

Experimenter runs the optimizer inside OpenShell. The trusted host runs task evaluations through Harbor and returns results and traces. The agent under test and the optimizer have separately configured model connections.

![Experimenter and candidate copies in OpenShell communicate with the trusted host task bridge.](assets/sandboxing.png)

**Figure 1.** *Experimenter and candidate copies in OpenShell communicate with the trusted host task bridge.*

Training tasks are available for diagnosis and candidate development. Validation task packages stay on the trusted host, where candidates are evaluated through the bridge. Test tasks are evaluated separately after selection. Held-out content must also stay out of agent source and other uploaded inputs.

For validation, the bridge exports only per-trial results and collected trajectory files; numeric metrics remain available in evaluation responses. Verifier references, files, logs, and other artifacts are excluded. Training exports are unrestricted. This restriction does not remove files exported by older runs.

## OpenShell setup

Install these prerequisites on the host where you run Experimenter:

- [Docker Engine](https://docs.docker.com/engine/install/) runs task containers
  and builds the optimizer's runtime image.
- [OpenShell](https://docs.nvidia.com/openshell/v0.0.116/about/installation)
  runs the optimizer sandbox. Follow its installation guide to set up the CLI
  and connect to a gateway.
- `ssh` and `rsync` synchronize artifacts from the sandbox to the host.
  Install them through your system's package manager.

Verify the gateway connection before launching an experiment:

```bash
openshell status
```

The gateway must be connected and authenticated. Experimenter configures model
providers to keep credentials outside the optimizer sandbox and restrict network
access to the configured services.

The launcher builds the optimizer's runtime image automatically from your Git
checkout. Commit local changes before launching.

Continue with [Run a benchmark](run-a-benchmark.md), or use the
[Smoke benchmark](../benchmarks/smoke/README.md#running-it) for a small end-to-end check.
