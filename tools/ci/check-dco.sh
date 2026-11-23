#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

status=0
# Merge commits are skipped: GitHub's "Update branch" creates them without a
# sign-off, and the repository only squash- or rebase-merges into main.
commits=$(git rev-list --no-merges "$1..$2")
for commit in $commits; do
    if ! git log -1 --format=%B "$commit" | grep -qE '^Signed-off-by: .+ <.+>'; then
        echo "error: commit $commit is missing a DCO sign-off" >&2
        status=1
    fi
done
exit "$status"
