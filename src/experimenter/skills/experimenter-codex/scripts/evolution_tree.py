#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run's EvolutionTree, built from eval-and-optimize/ the way the standard loop builds it.

The standard loop builds one ``EvolutionTree.from_candidates`` per round from the persisted
candidates, ``analysis/candidate-analyses.json`` and ``rejections/round-*.json``, and hands
it to the selector, proposer, round analysis and final report. This script gives every role
subagent that same view instead of each one assembling its own:

    evolution_tree.py --run-dir eval-and-optimize nodes            every node (slim candidate, analysis, rejections)
    evolution_tree.py --run-dir eval-and-optimize lineage agent-4  root-to-node ancestry
    evolution_tree.py --run-dir eval-and-optimize children agent-1 direct descendants
    evolution_tree.py --run-dir eval-and-optimize survivors        live candidates
    evolution_tree.py --run-dir eval-and-optimize proposer-context agent-0 agent-3
        the Proposer's survivor context: handle, rewards, slim metadata, architecture.md

``slim`` mirrors ``Candidate.slim()``: every reward channel without per-trial detail.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def slim(candidate: dict[str, Any]) -> dict[str, Any]:
    """``Candidate.slim()``: drop per-trial detail and trajectory detail."""
    copy = {key: value for key, value in candidate.items() if key != "trajectory_detail"}
    rewards = candidate.get("rewards")
    if isinstance(rewards, dict):
        copy["rewards"] = {
            channel: {key: value for key, value in record.items() if key != "trials"}
            if isinstance(record, dict)
            else record
            for channel, record in rewards.items()
        }
    return copy


class EvolutionTree:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.nodes: dict[str, dict[str, Any]] = {}
        self.unattributed_rejections: list[dict[str, Any]] = []
        for path in sorted((run_dir / "candidates").glob("*.json")):
            candidate = _load(path)
            self.nodes[candidate["label"]] = {"candidate": candidate, "analysis": None, "rejection_feedback": []}
        analyses_path = run_dir / "analysis" / "candidate-analyses.json"
        analyses = _load(analyses_path) if analyses_path.is_file() else {}
        for label, analysis in analyses.items():
            if label in self.nodes:
                self.nodes[label]["analysis"] = analysis
        for path in sorted((run_dir / "rejections").glob("round-*.json")):
            for rejection in _load(path):
                ancestor = rejection.get("ancestor")
                if ancestor in self.nodes:
                    self.nodes[ancestor]["rejection_feedback"].append(rejection)
                else:
                    self.unattributed_rejections.append(rejection)

    def _view(self, label: str) -> dict[str, Any]:
        node = self.nodes[label]
        candidate = node["candidate"]
        return {
            "label": label,
            "ancestor": candidate.get("ancestor"),
            "generation": candidate.get("generation"),
            "is_survivor": candidate.get("killed_generation") is None,
            "optimization_type": ((candidate.get("generated_from") or {}).get("payload") or {}).get(
                "optimization_type"
            ),
            "candidate": slim(candidate),
            "analysis": node["analysis"],
            "rejection_feedback": node["rejection_feedback"],
        }

    def all(self) -> dict[str, Any]:
        return {
            "nodes": {label: self._view(label) for label in self.nodes},
            "unattributed_rejections": self.unattributed_rejections,
        }

    def lineage(self, label: str) -> list[dict[str, Any]]:
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        while label:
            if label in seen:
                raise ValueError(f"Cycle in evolution tree at {label!r}")
            seen.add(label)
            chain.append(self._view(label))
            label = self.nodes[label]["candidate"].get("ancestor") or ""
        return list(reversed(chain))

    def children(self, label: str) -> list[dict[str, Any]]:
        return [self._view(child) for child, node in self.nodes.items() if node["candidate"].get("ancestor") == label]

    def survivors(self) -> list[str]:
        return [label for label, node in self.nodes.items() if node["candidate"].get("killed_generation") is None]

    def proposer_context(self, labels: list[str], agents_dir: Path) -> list[dict[str, Any]]:
        """The Proposer's ``survivor_context`` (``components/proposer.py``)."""
        context = []
        for label in labels:
            candidate = self.nodes[label]["candidate"]
            architecture = agents_dir / label / "architecture.md"
            text = architecture.read_text(encoding="utf-8") if architecture.is_file() else ""
            metadata = {k: v for k, v in slim(candidate).items() if k not in {"id", "entity_id", "run_id", "parent"}}
            context.append(
                {
                    "handle": label,
                    "reward": ((candidate.get("rewards") or {}).get("validation") or {}).get("metrics") or {},
                    "trajectory_reward": ((candidate.get("rewards") or {}).get("validation-trajectory") or {}).get(
                        "metrics"
                    )
                    or {},
                    "metadata": metadata,
                    "architecture": text or f"(architecture.md missing for {label})",
                }
            )
        return context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="eval-and-optimize/")
    parser.add_argument("--agents-dir", type=Path, help="candidate root (default: run.json's candidate_root)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("nodes")
    commands.add_parser("survivors")
    for name in ("lineage", "children"):
        commands.add_parser(name).add_argument("label")
    commands.add_parser("proposer-context").add_argument("labels", nargs="+")
    arguments = parser.parse_args()
    tree = EvolutionTree(arguments.run_dir)
    if arguments.command == "nodes":
        result: Any = tree.all()
    elif arguments.command == "survivors":
        result = tree.survivors()
    elif arguments.command == "lineage":
        result = tree.lineage(arguments.label)
    elif arguments.command == "children":
        result = tree.children(arguments.label)
    else:
        agents_dir = arguments.agents_dir
        if agents_dir is None:
            run = _load(arguments.run_dir / "run.json")
            root = (run.get("config_snapshot") or {}).get("candidate_root")
            agents_dir = Path(root) if root else arguments.run_dir / "agents"
        result = tree.proposer_context(arguments.labels, agents_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
