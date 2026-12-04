<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GAIA2

This recipe recreates 800 local Harbor CLI/MCP tasks from GAIA2's public
validation data. No GAIA2 scenarios, oracle artifacts, Harbor adapter files,
ARE filesystem files, or upstream source trees are stored in this repository.
They are downloaded into ignored local directories only when preparation runs.

## Sources

Preparation uses immutable revisions:

- GAIA2 scenarios:
  `meta-agents-research-environments/gaia2@78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99`;
- GAIA2 filesystem:
  `meta-agents-research-environments/gaia2_filesystem@132e26376f5e963bb59f64bcccdd02188cb08dee`;
- Harbor Gaia2 adapter:
  `harbor-framework/harbor@562060466ac8b5e5b77fd0d591eeb16945909f68`.

The preparer verifies the SHA-256 digest of every downloaded Harbor file. The
filesystem revision is embedded in the generated sidecar Dockerfile and is
downloaded only while Docker builds the generated task environment.

Preparation pins the template's standalone `fastmcp` to 4.1.4. The local
`sidecar_runtime.py` uses ARE 1.2.0's native turn triggers and placeholder
mapping so real agent deliveries unlock subsequent user messages and replies.
Oracle agent actions remain disabled. Native turn transitions retain the
sidecar's manually advanced, paused clock.

Review the upstream terms before use. The two Hugging Face dataset cards label
the data CC BY 4.0 and include additional notices for Llama-generated and
third-party content. Generated tasks and images are local artifacts; do not
publish them without reviewing the applicable terms.

## Prepare

From the repository root:

```bash
uv lock --script benchmarks/gaia2/prepare.py --check
uv run --frozen --script benchmarks/gaia2/prepare.py
```

The command downloads five configurations with 160 records each and writes
them to `benchmarks/gaia2/datasets/`. Expect approximately 810 MB of source
downloads, 2.7 GB of working cache, 505 MB of compressed scenarios, and 259 MB
for the filesystem downloaded during the first sidecar image build.

Tasks prepared before the turn-trigger fix must be regenerated in a new output
directory. `--resume` rejects tasks with a missing or outdated local runtime.
Keep previous datasets and results intact, and use fresh experiment directories
and baseline evaluations for the corrected harness. Frozen-agent retests measure
the harness's impact; a new optimization run is needed to assess search behavior
on the corrected training and validation environments.

Preparation refuses to overwrite existing tasks. Use `--resume` after an
interruption or `--clean` to deliberately recreate the output. To prepare only
the tasks required by a smoke run, pass a JSON array or `{"task_ids": [...]}`
to `--task-ids-file`; all 800 source IDs are still checked for uniqueness.

The stable task ID is `gaia2-<configuration>-<lowercase-source-id>`. The five
configuration names are `execution`, `search`, `adaptability`, `time`, and
`ambiguity`. Each generated task contains its compressed scenario, the fetched
Harbor runtime and verifier, and oracle artifacts derived from the source
scenario. Oracle files remain under `tests/` and are not mounted into the agent.

## Validate and run

Run the offline contract tests before a live smoke:

```bash
uv run --frozen pytest tests/test_gaia2_local_benchmark.py
```

To check native multi-turn progression without model calls, use an already-built
sidecar image and the checksum-pinned template cache created during preparation:

```bash
GAIA2_SIDECAR_IMAGE=<prepared-sidecar-image> \
GAIA2_HARBOR_TEMPLATES=benchmarks/gaia2/.cache/harbor \
uv run --frozen pytest tests/test_gaia2_local_benchmark.py -m integration -k sidecar_turns
```

The isolated check disables networking and verifies that follow-ups wait for
their prerequisite delivery, successive turns progress, and the clock stays
paused. It also executes every source statement in the local runtime.

The generated task agent has an empty allowlist; the experiment contract's
`allowed_hosts` adds the host of `INFERENCE_BASE_URL`. The verifier has public
network access for its LLM judge. Set `INFERENCE_BASE_URL`, `INFERENCE_API_KEY`
and `JUDGE_MODEL`; there is no default endpoint. Docker must be able to build the generated Compose
sidecar, which downloads the pinned GAIA2 filesystem on its first build.

After preparation, check and submit the local experiment contract with:

```bash
uv run --frozen experimenter benchmark check --config experiments/gaia2-experimenter.yaml --env-file .env
uv run --frozen experimenter benchmark submit --config experiments/gaia2-experimenter.yaml --env-file .env
```

That contract preserves the published AutoSaddler persona partition: 75 train,
65 validation, and 300 held-out test tasks. Preparation always checks the full
800-task source independently of the experiment split.

The repository-owned `gaia2-nooa` agent is a new maintained baseline, not a copy
of the registry agent used by earlier dashboard runs. Its prompt, CodeAct limits,
NOOA revision, and reasoning settings differ, so those recorded scores are not a
baseline measurement for this agent and must not be compared directly.

GAIA2 publishes only public validation data with oracle events. Experiment
train/validation/test roles are local optimization partitions, not official
GAIA2 splits or a blind test. Harbor CLI/MCP scores are not official leaderboard
results and do not establish parity with GAIA2's native ARE evaluation.
