#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A round's train batch, drawn exactly as the standard loop's batch mode draws it.

Mirrors ``_evaluate_train_candidates``: the sorted train task ids (the task directory
names), sampled with ``random.Random(train_batch_seed + round)``, at most the split's size,
then sorted. A Codex run and a standard run with the same seed therefore train-evaluate on the
same tasks in every round. Every survivor is evaluated on the whole batch, even one that
has a ``train`` channel from an earlier round's batch.

    train_batch.py --train-dir <datasets.train> --size K --seed S --round N [--out analysis/round-N-train-batch.json]

Prints (and with ``--out`` writes) ``{"round": N, "task_ids": [...]}``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def batch(task_ids: list[str], *, size: int, seed: int, round_num: int) -> list[str]:
    if size <= 0:
        raise ValueError("max_train_batch_tasks must be positive")
    if not task_ids:
        raise ValueError("the train split has no tasks")
    ordered = sorted(task_ids)
    rng = random.Random(seed + round_num)
    return sorted(rng.sample(ordered, min(size, len(ordered))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", type=Path, required=True, help="datasets.train from the loop inputs")
    parser.add_argument("--size", type=int, required=True, help="max_train_batch_tasks")
    parser.add_argument("--seed", type=int, required=True, help="train_batch_seed")
    parser.add_argument("--round", type=int, required=True, dest="round_num")
    parser.add_argument("--out", type=Path, help="analysis/round-<N>-train-batch.json")
    arguments = parser.parse_args()
    task_ids = [path.name for path in arguments.train_dir.iterdir() if (path / "task.toml").is_file()]
    result: dict[str, Any] = {
        "round": arguments.round_num,
        "task_ids": batch(task_ids, size=arguments.size, seed=arguments.seed, round_num=arguments.round_num),
    }
    text = json.dumps(result, indent=2)
    if arguments.out is not None:
        arguments.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
