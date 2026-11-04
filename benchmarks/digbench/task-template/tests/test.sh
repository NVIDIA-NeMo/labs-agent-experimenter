#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

mkdir -p /logs/verifier
python /tests/evaluate.py \
  --expected-game "${DIGBENCH_GAME}" \
  --state /logs/agent/digbench_state.json \
  --reward /logs/verifier/reward.json \
  --result /logs/verifier/result.json
