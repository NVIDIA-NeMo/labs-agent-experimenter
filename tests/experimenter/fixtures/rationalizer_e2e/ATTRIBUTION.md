<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Third-party benchmark content

The rationalizer and coder integration tests use a few tasks from public
benchmarks. Those tasks keep the upstream copyright and license. NVIDIA's
harness changes are listed below. Files not listed here are NVIDIA-written and
carry the repository's Apache-2.0 header.

Files with comment syntax name their upstream copyright holder and license in an
SPDX header. JSON and other files without comment syntax are covered by this
document. Files NVIDIA adapted also carry an NVIDIA copyright line. Copies marked unmodified differ from upstream only by that header;
`.tex` and `.txt` task data are byte-identical. The license texts are in
[`LICENSES/`](../../../../LICENSES) and the repository's root `LICENSE`.

## DABstep tasks

Tasks `dabstep-0005`, `-0049`, `-0070`, `-1273`, `-1305`, `-1464`, `-1681`,
`-1753`, `-1871` and `-2697` under `tasks/`, prepared like
[`benchmarks/dabstep`](../../../../benchmarks/dabstep/README.md):

- **Task files:** the
  [AdithyaSK/dabstep-harbor snapshot](https://huggingface.co/datasets/AdithyaSK/dabstep-harbor/tree/7b8511ba7efb81c3b8b961ade38ec4429cf706f1)
  on Hugging Face (CC-BY-4.0). The snapshot was generated with the
  [Harbor DABstep adapter](https://github.com/harbor-framework/harbor/tree/7d9a0b688898a11cd03cf14a21d51a9ab45d3b94/adapters/dabstep)
  (Apache-2.0, Harbor Framework contributors), whose `scorer.py` is adapted
  from the
  [official DABstep scorer](https://huggingface.co/spaces/adyen/DABstep/blob/main/dabstep_benchmark/evaluation/scorer.py).
  Tasks `1273`, `1464`, `1871` and `2697` are absent from the snapshot and
  reuse the snapshot's task `5` files.
- **Questions, guidelines and answers:** the DABstep development tasks in
  [Adyen's `dev.jsonl`](https://huggingface.co/datasets/adyen/DABstep/blob/297f1104cae47e36d2c14d5d1ad10dd123a7cc2c/data/tasks/dev.jsonl).
  DABstep: Data Agent Benchmark for Multi-step Reasoning © 2025 Alexander David
  Egg, Martin Iglesias Goyanes, Andreu Mora, Friso H. Kingma, Thomas Wolf,
  Leandro Von Werra. License: [CC-BY-4.0](../../../../LICENSES/CC-BY-4.0.txt).

| File | Status |
|---|---|
| `tests/scorer.py` | Unmodified snapshot copy |
| `solution/solve.sh`, `tests/test.sh` | Snapshot files with the official DABstep answer |
| `instruction.md` | Snapshot file with the official question and guidelines, plus an NVIDIA environment preamble |
| `task.toml` | Snapshot task metadata, converted by NVIDIA to Harbor task schema 1.4 |
| `environment/Dockerfile` | NVIDIA-written; matches [`benchmarks/dabstep`](../../../../benchmarks/dabstep/task-template/environment/Dockerfile) and downloads the unchanged DABstep corpus at build time |
| `../expected/dabstep-*.json` | NVIDIA-written test expectations; may quote task text |

## Terminal-Bench 2.1 tasks

Tasks `large-scale-text-editing` (author: Robert Zhang) and `overfull-hbox`
(author: Sam Buchanan) under `tasks/`, from
[Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1/tree/7131e4375048a0e408a8fb404b5f499d726b695b/tasks)
at `7131e4375048a0e408a8fb404b5f499d726b695b`. License: Apache-2.0.

| File | Status |
|---|---|
| `README.md`, `environment/gen_large_csv.py`, `environment/tests/gen_large_csv.py`, `tests/gen_large_csv.py`, `environment/tests/{input,main}.tex`, `environment/tests/synonyms.txt`, `tests/{input,main}.tex`, `tests/synonyms.txt` | Unmodified upstream copies |
| `instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/tests/test_outputs.py`, `tests/test_outputs.py` | Adapted by NVIDIA to run the task in a sidecar runtime |
| `solution/solve.sh` | The upstream solution, embedded and run in the sidecar runtime by an NVIDIA wrapper. Besides whitespace, the embedded `overfull-hbox` solution omits upstream's `export DEBIAN_FRONTEND=noninteractive`. |
| `tests/_verify_inner.sh` | The upstream `tests/test.sh`, run in the sidecar runtime; unchanged apart from whitespace |
| `tests/test.sh`, `tests/run_on_sidecar.py`, `environment/docker-compose.yaml`, `environment/runtime-server/*` | NVIDIA-written |

## tau2-bench tasks

Tasks `tau2-banking-knowledge-004` and `-005` under `tasks/`, from
[tau2-bench](https://github.com/sierra-research/tau2-bench) `banking_knowledge`
domain tasks `task_004` and `task_005`, compared at
`da0835f6c67baef58bdda18f2a3b037dfb3a1754`.

| File | Status |
|---|---|
| `environment/runtime-server/task_config.json`, `environment/runtime-server/verifier_config.json`, `tests/config.json` | The upstream task object, unchanged, wrapped with NVIDIA run settings |
| `instruction.md` | The upstream agent policy, wrapped with NVIDIA environment instructions |
| All other files, including `../tau2-ethos.md` | NVIDIA-written, from this repository's `benchmarks/tau-banking` task template |

tau2-bench is licensed under the MIT License:

```text
MIT License

Copyright (c) 2025 Sierra Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
