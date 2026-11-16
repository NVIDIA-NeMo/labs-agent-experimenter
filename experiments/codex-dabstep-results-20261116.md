<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DABstep Codex controls: three completed searches

All three searches tried 30 candidates and selected their final `agent-1` source.
Two runs have complete test evaluations. Run 5 is a partial publication snapshot:
its search and validation finished, but its test evaluation has not finished.
The repeat labels preserve the original run names.

| Run | Validation reward | Test reward | Test trials | Publication status |
| --- | ---: | ---: | ---: | --- |
| Shared baseline | 50.28% | 54.65% | 1,182 / 1,182 | Complete |
| [Codex repeat 2](results/dabstep/20261111T103432Z-dabstep-blog-dabstep-langchain-codex-repl-2-a07fd4f9/result.json) | 59.32% | 55.84% | 1,182 / 1,182 | Complete |
| [Codex repeat 3](results/dabstep/20261111T091945Z-dabstep-blog-dabstep-langchain-codex-repl-3-a65b488c/result.json) | 55.93% | 60.74% | 1,182 / 1,182 | Complete |
| [Codex repeat 5](results/dabstep/20261112T110914Z-dabstep-blog-dabstep-langchain-codex-repl-5-17990360/result.json) | 61.02% | Pending | Pending | Partial |

Rewards retain the saved aggregation policy, including zero reward for harness
errors. The completed test evaluations contain 33 errors in repeat 2 and 23 in
repeat 3. No partial test reward is reported for repeat 5, and no three-run test
average is calculated.

## Configuration and provenance

- Agent under test: `nvidia/deepseek-ai/deepseek-v4-flash`, high reasoning effort.
- Codex optimizer: `openai/openai/gpt-5.6-terra`, medium reasoning effort.
- Budget: 30 candidates per search; one attempt per task during search evaluations.
- Task selections: 10 training, 59 validation, and 394 held-out test tasks. Training
  overlaps validation as explicitly declared in the saved contracts. Task order
  and the exclusion of `dabstep-2697` are preserved.
- Final test evaluation: three attempts per task, totaling 1,182 trials per run.
- Shared baseline: `exp_29e3c6ca6fef4464a99464c64e4f2a06`, reused without changing its
  recorded source, measurements, or retry policy.
- Baseline source revision: `2d2a6079ab9c442968f435110d05792c31867503`.
- Contract source revision: `104b30eba6aa5cc4865bcadea74e679bfcfe9da4`.

| Repeat | Submission | Optimizer resumes |
| --- | --- | ---: |
| 2 | `exp_0534165c7cd44530a91cfbf0b9d3df98` | 1 |
| 3 | `exp_2950de6612024962a1f390601281f3de` | 0 |
| 5 | `exp_2c6dfd47ef1e4bde822cc1cbd8ba3340` | 3 |

The result records retain their original execution metadata, including recovery
history and runtime image information. Repeat 2's final iteration summary records
runtime image revision `2eb8a1053f17074eb1a902f138949af9e0f1bab3`, while its
contract revision remains `104b30eba6aa5cc4865bcadea74e679bfcfe9da4`.

The dashboard records contain the baseline and selected source as candidate
entities. The 30-candidate search budget is independently checked against each
completed optimizer's `runtime_metadata.candidates_tried`; it is not inferred
from the number of exported candidate entities. Adjacent `verification.json`
files record these checks, the shared baseline summary digest, and the result
export digest. For repeats 2 and 3, all 1,182 selected-test source result hashes
are verified against the saved Harbor trial files, with exactly three results
for each of the 394 task IDs.

## Refresh the pending snapshot

After repeat 5 finishes its test evaluation, record it again without
`--include-incomplete`, verify its complete trial coverage and source hashes,
and replace the partial export and its verification file. Update this table
to reference the resulting record identity.

Validation selects candidates during optimization; held-out test results do not
select a different candidate. The original artifacts remain authoritative and
are not modified by publication.
