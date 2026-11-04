<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DABstep

These commands assume you have [installed Experimenter](../../README.md#install)
and activated its virtual environment. Run them from the repository root.

1. **Use Harbor tasks.** Experimenter evaluates [Harbor task folders](https://docs.harborframework.com/tasks/overview).
   Each financial-data question is a task with a shared corpus in `/workdir/data/`
   and an answer file at `/workdir/answer.txt`.
2. **Prepare the dataset.** From the repository root, run:

   ```bash
   python benchmarks/dabstep/prepare.py
   ```

   [prepare.py](prepare.py) downloads immutable public sources and creates all
   454 `dabstep-NNNN/` tasks in `datasets/`, beside this README. Internet access to
   Hugging Face and Git are required during preparation. Existing datasets are rejected;
   move an old dataset aside before preparing again.
3. **Run the experiment.** [baselines/nooa/](baselines/nooa/) contains the NOOA baseline, its
   [Harbor wrapper](baselines/nooa/harbor_wrapper.py), and locked dependencies.
   The [experiment contract](../../experiments/dabstep-experimenter.yaml)
   uses DeepSeek V4 Flash with high reasoning and optimizes `reward`.
   Complete [OpenShell setup](../../docs/sandboxing.md#openshell-setup), set
   `INFERENCE_API_KEY`, commit source/config changes, and run:

   ```bash
   experimenter-benchmark --config experiments/dabstep-experimenter.yaml --output ./artifacts/dabstep
   ```

## Preparation details

The recipe imports 450 tasks from the public
[AdithyaSK/dabstep-harbor snapshot](https://huggingface.co/datasets/AdithyaSK/dabstep-harbor/tree/7b8511ba7efb81c3b8b961ade38ec4429cf706f1).
It applies all ten development tasks from the original Adyen release, adding
`1273`, `1464`, `1871`, and `2697` from
[Adyen's pinned dev.jsonl](https://huggingface.co/datasets/adyen/DABstep/blob/297f1104cae47e36d2c14d5d1ad10dd123a7cc2c/data/tasks/dev.jsonl),
whose SHA-256 is checked before use. This retains the pinned task `1871`
answer, predating Adyen's later rounding correction. These four tasks are absent
from the Harbor snapshot but are required by the existing training selection.
All ten development tasks retain the original release's guidelines and answers.
Their instruction, verifier, and oracle use the downloaded Harbor task's format with the official
question, guidelines, and answer substituted locally.

Preparation uses [task-template/](task-template/) for Harbor 1.4 metadata,
preserves upstream questions, answers, scorer, timeouts, and resources, and adds
the existing task-container instruction preamble. Each task's self-contained
Dockerfile builds its environment from digest-pinned official Ubuntu 24.04 and
`uv` 0.9.14 images. It downloads and verifies the pinned corpus at build time;
no corpus is downloaded at task runtime. Docker reuses common build layers across
tasks. Image builds and baseline dependency installation require network access during
environment setup. The agent's allowlist includes the model endpoint.

Downloaded payloads stay in Git-ignored `datasets/` and Hugging Face's
local cache. Do not commit them or force-add that directory.
The preparation and run commands do not use the optimization dataset registry.

The current contracts select **10/59/394** train/validation/test tasks. Task
`2697` is incorrect and excluded from the run selections; task `2729` replaces
it in training. Task `2729` was already in validation, so removing `2697`
reduces validation from 60 tasks to 59 without introducing a duplicate. All ten
training tasks intentionally also appear in validation, as declared by
`allow_task_overlap`; test remains held out and unchanged. Preparation preserves
the pinned upstream corpus independently of these corrected run selections.

Check an oracle on `dabstep-0005` before optimizing. The oracle writes the
downloaded answer and the unchanged upstream scorer must emit reward `1`.
Update model names, endpoints, keys, and allowed hosts in the contract for another
provider. To try another agent, replace `baselines/nooa/`, update [ETHOS.md](baselines/nooa/ETHOS.md), and
adjust the contract's wrapper `import_path` if needed. Model generations are
stochastic; the recipe fixes benchmark inputs and grading, not generated answers.

## Task environment

Task containers include Python and the DABstep data in `/workdir/data/`.
The data is downloaded and checked during the build, which requires internet
access. Evaluation uses the local data.

The questions, answers, corpus, and official scorer are CC BY 4.0; credit
[Egg et al., DABstep (2025)](https://arxiv.org/abs/2506.23719). See the
[third-party notices](../../NOTICE) for licensing information.

## LangChain baseline

The repository also owns [baselines/langchain/](baselines/langchain/). It
retains the original baseline's tools, system prompt, trace exporter,
and dependency lock. Local integration uses `uv sync --frozen`, the standard
`/workspace/traces` location, and explicit model/environment forwarding. It also
honors `AUT_REASONING_EFFORT` when set and reports subprocess failures.

The agent uses LangChain's LangGraph-backed `create_agent` loop with a 500-step
recursion limit, increased from 100. The task timeout also bounds execution.
Shell output uses UTF-8 replacement decoding for invalid bytes. Missing, empty,
or unreadable traces fail the trial explicitly, with diagnostics saved in
`trace-error.txt` and agent metadata alongside process stdout/stderr.

Prepare the dataset once with the recipe above. Set `benchmark_path` to this
folder and `baselines: [dabstep-langchain]` to select the LangChain agent and its
own ETHOS and framework guidance from [baseline.yaml](baseline.yaml). NOOA
continues to use `baselines: [dabstep-nooa]`. Both run on the same prepared tasks;
neither fetches an external agent registry. The comparison contracts are in
`experiments/blog/dabstep-langchain-*.yaml`.
