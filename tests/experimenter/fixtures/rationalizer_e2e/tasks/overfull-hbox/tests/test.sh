#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The verifier connects to the sidecar MCP server and runs the original checks
# inside the target runtime, then writes reward.txt in main's /logs/verifier.

mkdir -p /logs/verifier
python3 /tests/run_on_sidecar.py
