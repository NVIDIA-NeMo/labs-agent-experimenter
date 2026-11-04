<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Goal tree

Read `../goal-tree.md`: its first section for mode `generate`, its second for mode
`update`. Follow the section for your mode exactly. Your message gives the `ethos` path,
the mode, the round, the latest tree (update) and the output path,
`eval-and-optimize/analysis/round-<N>-goal.json`.

Never read the candidate root (`agents/`), `eval-and-optimize/results/`, candidate records or anything
under the validation split. The tree describes what the task requires, not what a candidate
does.

Then check what you wrote:

- generate: `python eval-and-optimize/scripts/goal_tree.py check <output>`
- update: `python eval-and-optimize/scripts/goal_tree.py check <output> --previous <latest tree> --round <round>`

It applies the goal tree's validation rules, stamps new nodes with the round, and
rewrites the file in its canonical layout. Fix what it reports and run it again.
