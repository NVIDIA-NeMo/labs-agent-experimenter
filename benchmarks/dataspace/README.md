<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dataspace

This recipe recreates the 60 locally gradable Dataspace tasks from the official
public release. It commits no upstream source, questions, workspaces, reference
answers, evaluator code, or workbench files. Preparation downloads those artifacts
into ignored `datasets/` and `.cache/` directories.

Dataspace publishes all 410 task inputs, but only 60 tasks have public reference
answers and frozen evaluation configurations. The other 350 tasks cannot be scored
locally and are deliberately excluded.

## Pinned public sources

- Hugging Face dataset `HKUSTDial/DataSpace` at
  `96be19257d7aa251dbce4771d46a26fc36f6dc52`;
- `DataSpace-Benchmark.zip`, SHA-256
  `68f221fafcf0b50396eca55f8298af1ad73d586a6cac6995916afca535a560af`;
- official GitHub repository and evaluator at
  `6491caa4c70cc06cacb6103ba73cefb00746abfe`.

The upstream repository and dataset card identify the code and dataset as MIT.
Review the upstream terms before use or redistribution. Generated tasks remain local.

## Prepare

Prerequisites are Git, Docker with BuildKit, approximately 6 GB of free disk space,
and network access to GitHub, Hugging Face, Debian, PyPI, and GHCR. From the repository
root:

```bash
uv lock --script benchmarks/dataspace/prepare.py --check
uv run --frozen --script benchmarks/dataspace/prepare.py --build-images
```

The script currently has no third-party Python dependencies, so its committed lockfile
is intentionally minimal. It is still required for the documented `--check` and
`--frozen` commands; without it, uv ignores `--frozen` for the script.

This clones the pinned upstream repository into the ignored cache, builds its official
`dataspace-workbench:1.0` image, layers the locked local baseline runtime on it, verifies
the 2.88 GB release archive, validates all 410 source records and all 60 public
references, and writes `benchmarks/dataspace/datasets/task_*`.

The upstream workbench pins its Python base image and Python packages, but installs
Debian packages from the live Bookworm repositories. Its source and build instructions
are reproducible; the final image is not guaranteed to be byte-identical across dates.

Preparation refuses to overwrite tasks. Use `--resume` after interruption or `--clean`
to recreate the output. For a bounded smoke, pass a JSON list such as `["task_10"]`
with `--task-ids-file`; the full source corpus is still validated. An already downloaded
archive may be supplied with `--archive` and is always checksum-verified.

Each task packages a deterministic `workspace.tar.gz`, instruction, official gold and
frozen configuration, the downloaded official evaluator, and a repository-owned Harbor
adapter. Gold and evaluator files live only in `tests/` and are never copied into the
agent image. The generated oracle writes a deliberately wrong answer: reward 0 proves
the plumbing ran; reward 1 is a gold-leak failure.

## Validate and run

```bash
uv run --frozen pytest tests/test_dataspace_local_benchmark.py
```

Set `INFERENCE_API_KEY` in the host environment or env file. The blog configs
supply `AUT_MODEL_NAME` and `INFERENCE_BASE_URL`; all three values are required by
the baseline agent. Model names include their LiteLLM provider prefix. The agent
phase has an empty allowlist; the experiment contract adds only the inference host.

After preparation, check and submit the maintained 27/17/16 split with:

```bash
uv run --frozen experimenter benchmark check --config experiments/blog/dataspace-nooa-experimenter.yaml --env-file .env
uv run --frozen experimenter benchmark submit --config experiments/blog/dataspace-nooa-experimenter.yaml --env-file .env
```

Those roles reproduce the registry’s established optimization partition. They are
local partitions of the 60 public-reference tasks, not official train/test splits and
not comparable to the leaderboard over all 410 tasks. Both blog profiles use three baseline/final evaluation attempts. The Experimenter
profile uses one attempt during search, a 30-candidate budget, and up to three
proposals per round. Ten full rounds consume that budget; this is not a minimum
round guarantee because a run can exit early. Run the standalone baseline with
`experiments/blog/dataspace-nooa-baseline.yaml` using the same check/submit commands.

## Baseline provenance

`baselines/nooa/` contains the `dataspace-nooa` version 1.2 baseline. Local
integration exposes the complete instruction through its annotated parameter,
without duplicating it in context. The Harbor wrapper uploads candidate helper
modules while excluding environment files, caches, traces, and artifacts.
The launcher is unchanged. Project metadata and the dependency lock select the
same verified NOOA revision as Experimenter:
`54fe49c1d2360643439c287e9a25d9bf3178df2e`. Original source hashes and local
integration hashes are retained in the manifest.
`source-manifest.json` also records the `ETHOS.md` hash, public source pins, task IDs,
and reference workspace hashes.

`Dockerfile.runtime` bakes the maintained locked agent dependencies into the official
workbench image. Its build context is only `baselines/nooa/`, excluding downloaded
questions, workspaces, and reference answers. The baseline and optimization profiles
share this source, specification, dependencies, model, task partitions, and task
execution settings. Historical dashboard scores used different evaluation policies;
measure a fresh baseline under these profiles for comparisons.
