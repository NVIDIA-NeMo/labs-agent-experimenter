<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dataspace baseline ethos

Solve analytical questions over heterogeneous, task-local workspaces. Discover relevant
evidence across structured data, documents, images, and video, then write the complete
answer as the contracted CSV artifact.

The baseline may improve its generic exploration, extraction, reasoning, and validation
workflow. It must not encode task answers or task-specific solvers, read verifier files,
contact the network for data, change benchmark inputs, or weaken the official evaluator.

Candidate selection uses only train and validation tasks. The test role remains held out
for final comparison. A task receives the official binary Dataspace accuracy reward.
