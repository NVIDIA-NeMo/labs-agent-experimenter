<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DiG-bench shared baseline

Completed baseline: 27 training, 18 validation, and 18 test attempts (three per task). The held-out levels-solved ratio is **59/171 = 34.50%**; mean per-task progress is **36.31%** and fully solved games **1/18**.

One missing training verifier output was recovered using the unchanged original verifier. Training mean progress is 21.95%; validation and test measurements are unchanged. The original omission influenced search feedback in the accompanying optimization run; replay cannot undo that effect. Execution failures are retained.

[verification.json](verification.json) records the 63 per-trial level counts, recovered-score flags, and hashes. This is a reported-score recovery, not a new baseline evaluation.
