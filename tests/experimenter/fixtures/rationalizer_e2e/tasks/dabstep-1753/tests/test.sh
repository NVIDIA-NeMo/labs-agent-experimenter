#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 Alexander David Egg, Martin Iglesias Goyanes, Andreu Mora, Friso H. Kingma, Thomas Wolf, Leandro Von Werra
# SPDX-FileCopyrightText: AdithyaSK (dabstep-harbor)
# SPDX-FileCopyrightText: Harbor Framework contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND CC-BY-4.0
# From AdithyaSK/dabstep-harbor on Hugging Face, with the official DABstep answer; modified by NVIDIA.

set -Eeuo pipefail

echo "=== DABstep Test Execution ==="

mkdir -p /logs/verifier

# Check answer file exists
if [ ! -f /workdir/answer.txt ]; then
    echo "Error: /workdir/answer.txt not found"
    echo 0 > /logs/verifier/reward.txt
    exit 0
fi

# Read agent answer
agent_answer=$(cat /workdir/answer.txt | head -1 | xargs)

# Expected answer (replaced by adapter)
expected_answer=$(cat <<'ANSWER_EOF'
384, 394, 276, 150, 536, 286, 163, 36, 680, 939, 428, 813, 556, 51, 53, 572, 960, 64, 709, 454, 595, 725, 473, 347, 477, 608, 868, 741, 231, 107, 626, 249, 123, 381
ANSWER_EOF
)

echo "Expected: $expected_answer"
echo "Got: $agent_answer"

# Use DABstep scorer for fuzzy comparison
set +e
python3 /tests/scorer.py "$agent_answer" "$expected_answer"
exit_code=$?
set -e

if [ $exit_code -eq 0 ]; then
    echo "Correct answer"
    echo 1 > /logs/verifier/reward.txt
else
    echo "Incorrect answer"
    echo 0 > /logs/verifier/reward.txt
fi

exit 0
