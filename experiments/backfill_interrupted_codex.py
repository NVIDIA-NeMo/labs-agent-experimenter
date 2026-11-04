# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover usage for a published Codex control that stopped before exporting a run."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.results import validate_result  # noqa: E402
from experiments.token_usage import attach_usage, codex_usage, trial_usage, validate_usage  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_interrupted_usage(record: dict[str, Any], family: Path, last_evaluation: int) -> dict[str, Any]:
    """Limit extraction to explicitly selected, hash-verified publication evidence."""
    optimization = record["optimization"]
    if optimization.get("kind") != "coding-agent-control" or optimization.get("winner") is not None:
        raise ValueError("Expected an interrupted Codex control with no submitted winner")
    if last_evaluation < 1:
        raise ValueError("The last published evaluation must be positive")
    iteration = family / "iterations" / optimization["iteration"]
    live = iteration / "experiment/openshell-live"
    summaries = live / "coding-agent-evaluations"
    selected = optimization["holdout_selection"]["candidate"]
    selected_invocation = int(selected.rpartition("-")[2])
    if selected_invocation > last_evaluation:
        raise ValueError("Selected evaluation is outside the published snapshot")
    artifact_root = family.parents[2]
    heldout = artifact_root / "evaluations" / selected / "test"
    pins = {
        family / "resolved-config.yaml": "resolved_config_sha256",
        summaries / "0001-validation.json": "baseline_validation_sha256",
        summaries / f"{selected_invocation:04d}-validation.json": "candidate_validation_sha256",
        heldout / "summary.json": "candidate_test_summary_sha256",
    }
    provenance = {}
    for path, key in pins.items():
        actual = digest(path)
        if actual != record["artifacts"][key]:
            raise ValueError(f"Submitted snapshot differs from usage source: {key}")
        provenance[str(path.relative_to(artifact_root))] = actual

    rows = []
    seen = set()
    validation_tasks = {task["id"] for task in optimization["candidates"][0]["evaluations"]["validation"]["tasks"]}
    for invocation in range(1, last_evaluation + 1):
        path = summaries / f"{invocation:04d}-validation.json"
        raw = json.loads(path.read_text())
        provenance[str(path.relative_to(artifact_root))] = digest(path)
        if {trial["task_id"] for trial in raw["trials"]} != validation_tasks:
            raise ValueError(f"Evaluation {invocation} has different validation tasks")
        for trial in raw["trials"]:
            uri = urlparse(trial["resources"]["trial_dir"]["uri"])
            prefix = "/workspace/experimenter/run/eval-and-optimize/"
            if uri.scheme != "file" or not uri.path.startswith(prefix):
                raise ValueError("Unexpected trial artifact URI")
            relative = Path(uri.path.removeprefix(prefix)) / "result.json"
            result_path = (live / "eval-and-optimize" / relative).resolve()
            if not result_path.is_relative_to((live / "eval-and-optimize").resolve()):
                raise ValueError("Trial artifact escaped its evaluation directory")
            candidate = optimization["baseline"] if invocation == 1 else f"agent-1-invocation-{invocation:04d}"
            add_trial(rows, seen, result_path, record, candidate, "validation", invocation - 1, trial)

    test_count = 0
    for path in sorted((heldout / "results").glob("**/result.json")):
        raw = json.loads(path.read_text())
        if not raw.get("trial_name"):
            continue
        add_trial(rows, seen, path, record, selected, "submitted test", selected_invocation - 1)
        test_count += 1
    selected_record = next(candidate for candidate in optimization["candidates"] if candidate["id"] == selected)
    expected_test = selected_record["evaluations"]["test"]["expected_trials"]
    if test_count != expected_test:
        raise ValueError(f"Expected {expected_test} held-out trials, found {test_count}")

    log = live / "coding-agent/codex.jsonl"
    usage, errors = codex_usage(log)
    provenance[str(log.relative_to(artifact_root))] = digest(log)
    if usage is None:
        raise ValueError("Codex token snapshots are missing")
    rows.append(
        {
            "id": hashlib.sha256(b"interrupted-codex:" + record["run"]["id"].encode()).hexdigest(),
            "stage": "coding-agent",
            "candidate": None,
            "generation": None,
            "reference": False,
            "model": optimization["models"]["smart"],
            **usage,
        }
    )
    ledger = {
        "version": 1,
        "coverage": "partial",
        "artifact_errors": errors,
        "sources_sha256": provenance,
        "last_completed_evaluation": last_evaluation,
        "rows": rows,
        "note": (
            "Recorded validation evaluations 1 through "
            f"{last_evaluation}, the selected candidate's standalone holdout, and the latest cumulative "
            "Codex snapshot per thread. The optimizer was interrupted; no winner was submitted. "
            "Codex usage is undated and is not assigned to candidate rounds. The reused baseline test "
            "belongs to another run and is excluded. Missing tokens and verifier usage remain unknown; "
            "these are partial recorded quantities, not provider billing."
        ),
    }
    validate_usage(ledger)
    return ledger


def add_trial(
    rows: list[dict[str, Any]],
    seen: set[str],
    path: Path,
    record: dict[str, Any],
    candidate: str,
    stage: str,
    generation: int,
    summary_trial: dict[str, Any] | None = None,
) -> None:
    raw = json.loads(path.read_text())
    if summary_trial is not None and raw["trial_name"] != summary_trial["id"]:
        raise ValueError("Saved trial does not match the evaluation summary")
    identity = raw["id"]
    if identity in seen:
        raise ValueError("Duplicate execution in the publication snapshot")
    seen.add(identity)
    rows.append(
        {
            "id": hashlib.sha256(identity.encode()).hexdigest(),
            "trial_id": raw["trial_name"],
            "stage": stage,
            "candidate": candidate,
            "generation": generation,
            "reference": False,
            "model": record["run"]["model"],
            "result_sha256": digest(path),
            **trial_usage(path, (summary_trial or {}).get("metadata")),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("family", type=Path)
    parser.add_argument("--last-evaluation", type=int, required=True)
    args = parser.parse_args()
    record = json.loads(args.result.read_text())
    attach_usage(record, collect_interrupted_usage(record, args.family, args.last_evaluation))
    validate_result(record)
    args.result.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
