#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The candidate limit (``max_candidates``), counted from the candidate records.

Mirrors the check at the top of each round of the standard evolutionary loop: every candidate
record except the baseline is a successfully built candidate, killed ones included (a
failed build leaves a rejection, not a record). With nothing remaining the run stops;
otherwise the round proposes at most ``min(max_proposals, remaining)``.

    candidate_budget.py --candidates-dir candidates --max-candidates N --max-proposals P

Prints ``{"built": int, "remaining": int, "max_proposals": int, "stop": bool}``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BASELINE = "agent-0"


def budget(labels: list[str], *, max_candidates: int, max_proposals: int) -> dict[str, Any]:
    built = sum(label != BASELINE for label in labels)
    remaining = max_candidates - built
    return {
        "built": built,
        "remaining": max(remaining, 0),
        "max_proposals": max(min(max_proposals, remaining), 0),
        "stop": remaining <= 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, required=True)
    parser.add_argument("--max-proposals", type=int, required=True)
    arguments = parser.parse_args()
    labels = [path.stem for path in sorted(arguments.candidates_dir.glob("agent-*.json"))]
    result = budget(labels, max_candidates=arguments.max_candidates, max_proposals=arguments.max_proposals)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
