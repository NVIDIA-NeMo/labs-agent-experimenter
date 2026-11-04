<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Score trajectories

Read `../trajectory-scoring.md` and follow it exactly. Your message holds one group from
`goal_tree.py groups`: a leaf (`node_id`, `goal`), a `task_id`, each candidate's trace URI
under `traces`, and the `output` path. Do not run `goal_tree.py groups` yourself; score
exactly the group you were given.

These are validation traces. Read only the trace files you were given. Never read the task's
verifier, its expected answer (`tests/`, `reward.txt`, `test-stdout.txt`) or the trial's
metrics: they are outcome signals, and the score must come from the trace alone.

Then run `python eval-and-optimize/scripts/goal_tree.py check-scores <output> --labels <labels in traces>`
and fix what it reports.
