<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Baseline candidate

Done by the run driver once per fresh run. Read `../state-schema.md` first.

## Steps

1. **Commit agent-0 with the script** — the deterministic part:
   `python eval-and-optimize/scripts/baseline.py --run-dir eval-and-optimize --agent-source <agent_source> --candidate-root <candidate_root>`.
   It records a pre-seeded `<candidate_root>/agent-0/` in place
   (`experimenter codex prepare` seeds it with the unchanged agent) or copies
   `agent_source` there. Either way it leaves out what a fork never inherits:
   `eval-and-optimize`, `artifacts`, `dataset`, `scratch`, `.git`, `.runtime-cache`,
   `.claude`, `.uv`, `.venv` and `__pycache__` at any depth, names matching `*traces*` or
   `*eval-and-optimize_*`, and the top-level `architecture.md` (step 2 writes it afresh). It takes
   `run_id` from `run.json`'s `id`, writes
   `candidates/agent-0.json` (generation 0, a `baseline` proposal whose
   description equals the record's) and validates it with
   `check_records.py candidate`. It refuses to overwrite an existing record.
   If it fails, fix the cause it reports and rerun it; never write the record
   by hand.

2. **Describe the baseline.** If `<candidate_root>/agent-0/architecture.md`
   does not exist, write it before round 0: follow `../architecture.md` with
   `workdir` = `<candidate_root>/agent-0` and the loop inputs' `source_path` and
   `entrypoint`, both relative to that directory (when they are `none`, infer them from
   the ETHOS or the directory structure). The file
   does not exist yet, so author it from scratch in that format: the Mermaid
   diagram with its node shapes and arrows, then `## Types` and
   `## Prompts`. The propose role (`propose.md`) works at this graph level and
   does not read source. Check it with
   `python eval-and-optimize/scripts/check_records.py architecture <file>`.
3. Do not evaluate here: the evaluate step (`evaluate.md`) follows immediately.
