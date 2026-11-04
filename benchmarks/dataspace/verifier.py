# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the official directory-oriented Dataspace evaluator to one Harbor task."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def write_reward(path: Path, reward: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{reward}\n", encoding="utf-8")


def run(task_id: str, tests: Path, prediction: Path, reward_path: Path, summary_path: Path) -> int:
    required = (tests / "evaluate.py", tests / "gold.csv", tests / f"{task_id}.json")
    if missing := [str(path) for path in required if not path.is_file()]:
        write_reward(reward_path, 0)
        print(f"Harness error: missing verifier inputs: {missing}", file=sys.stderr)
        return 1
    if not prediction.is_file():
        write_reward(reward_path, 0)
        print(f"No prediction at {prediction}; reward=0")
        return 0

    with tempfile.TemporaryDirectory(prefix=f"dataspace-{task_id}-") as temporary:
        root = Path(temporary)
        predictions = root / "predictions" / task_id
        gold = root / "gold" / task_id
        configs = root / "configs"
        predictions.mkdir(parents=True)
        gold.mkdir(parents=True)
        configs.mkdir()
        shutil.copyfile(prediction, predictions / "prediction.csv")
        shutil.copyfile(required[1], gold / "gold.csv")
        shutil.copyfile(required[2], configs / f"{task_id}.json")
        summary = root / "summary.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(required[0]),
                "--prediction-root",
                str(root / "predictions"),
                "--gold-root",
                str(root / "gold"),
                "--config-root",
                str(configs),
                "--output",
                str(summary),
            ],
            check=False,
            text=True,
            capture_output=True,
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        if completed.returncode == 2 or not summary.is_file():
            write_reward(reward_path, 0)
            print(f"Harness error: official evaluator exited {completed.returncode}", file=sys.stderr)
            return 1
        try:
            result = json.loads(summary.read_text(encoding="utf-8"))
            if result.get("task_count") != 1 or result.get("passed_task_count") not in (0, 1):
                raise ValueError(f"unexpected evaluator summary: {result}")
            reward = int(result["passed_task_count"])
        except (OSError, ValueError, json.JSONDecodeError) as error:
            write_reward(reward_path, 0)
            print(f"Harness error: {error}", file=sys.stderr)
            return 1
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary, summary_path)

    write_reward(reward_path, reward)
    print(f"{task_id}: reward={reward}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--tests-dir", type=Path, default=Path("/tests"))
    parser.add_argument("--prediction", type=Path, default=Path("/mnt/output/prediction.csv"))
    parser.add_argument("--reward-path", type=Path, default=Path("/logs/verifier/reward.txt"))
    parser.add_argument("--summary-path", type=Path, default=Path("/logs/verifier/evaluation_summary.json"))
    args = parser.parse_args()
    return run(args.task_id, args.tests_dir, args.prediction, args.reward_path, args.summary_path)


if __name__ == "__main__":
    raise SystemExit(main())
