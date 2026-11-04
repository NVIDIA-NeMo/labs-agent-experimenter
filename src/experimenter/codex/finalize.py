# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``experimenter codex finalize``: leave a run with valid records and an audited winner.

The loop selects its own winner. When the user stopped the session first, finalize
falls back deterministically to the best validation reward among the recorded
candidates (oldest first on ties), and to the baseline when nothing beats it.

It also audits what the agent could not have written itself: the review passes the
harness ran, and, from Codex's own session logs, whether every turn ran confined
(permission profile, no network) and whether the agent asked to escalate.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from experimenter.codex.harness import EvaluationLedger, load_config, pending_work, review_audit, write_json_atomically
from experimenter.codex.layout import RunLayout
from experimenter.codex.prepare import STRATEGY, load_prepared
from experimenter.entities import Candidate, DataValue, ExperimentRun, Proposal, ResourceRef, TokenObservation
from experimenter.runtime_layout import validate_candidate_label

_LABEL_NUMBER = re.compile(r"agent-([0-9]+)")
SESSION_SOURCE = "Codex session"


def _load_candidate(path: Path) -> Candidate:
    """Load a loop-written candidate, repairing only a drifted description.

    ``description`` is a derived copy of ``generated_from.description``, and a coding
    agent may write its own summary there instead. The embedded Proposal is the
    authoritative account, so the copy is rebuilt from it rather than discarding a
    scored candidate. Any other inconsistency, including a disagreeing ``ancestor``,
    still rejects the record.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    origin = document.get("generated_from") if isinstance(document, dict) else None
    if isinstance(origin, dict) and isinstance(origin.get("description"), str):
        if document.get("description") != origin["description"]:
            document = {**document, "description": origin["description"]}
    return Candidate.model_validate(document)


def _write_entity(path: Path, entity: ExperimentRun | Candidate) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(entity.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _label_order(candidate: Candidate) -> tuple[int, int]:
    match = _LABEL_NUMBER.fullmatch(candidate.label)
    return candidate.generation, int(match.group(1)) if match else 0


def _validation_reward(candidate: Candidate) -> float | None:
    if "validation" not in candidate.rewards:
        return None
    value = candidate.rewards["validation"].metrics.get("reward")
    return float(value) if value is not None else None


def _baseline(run_id: str, artifact: Path) -> Candidate:
    description = "baseline: the agent under test, unchanged"
    return Candidate(
        run_id=run_id,
        label="agent-0",
        generated_from=Proposal(description=description, kind="import"),
        description=description,
        artifact=ResourceRef(uri=artifact.resolve().as_uri(), description=description),
    )


def session_audit(codex_home: Path, *, held_out: Path, evaluator: Path) -> dict[str, Any]:
    """Read the run's Codex session logs: confinement of every turn, escalation requests and token usage.

    Codex writes these logs itself, outside the sandbox, so the agent cannot edit them.
    """
    sessions = sorted((codex_home / "sessions").rglob("rollout-*.jsonl"))
    unconfined: list[str] = []
    escalations: list[str] = []
    usage: list[TokenObservation] = []
    versions: set[str] = set()
    policies: set[str] = set()
    for path in sessions:
        session_id, model, total = path.stem, None, None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind, payload = event.get("type"), event.get("payload")
            if not isinstance(payload, dict):
                continue
            if kind == "session_meta":
                session_id = str(payload.get("id") or session_id)
                if payload.get("cli_version"):
                    versions.add(str(payload["cli_version"]))
            elif kind == "turn_context":
                model = payload.get("model") or model
                policies.add(str(payload.get("approval_policy")))
                if problem := _unconfined(payload, held_out=held_out, evaluator=evaluator):
                    unconfined.append(f"{session_id}: {problem}")
            elif kind == "response_item" and payload.get("type") == "function_call":
                if "require_escalated" in str(payload.get("arguments", "")):
                    escalations.append(f"{session_id}: {payload.get('name')}")
            elif kind == "event_msg" and payload.get("type") == "token_count":
                info = payload.get("info")
                if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
                    total = info["total_token_usage"]
        if total is not None and model:
            usage.append(
                TokenObservation(
                    id=f"codex:{session_id}",
                    model=str(model),
                    input_tokens=total.get("input_tokens"),
                    cache_tokens=total.get("cached_input_tokens"),
                    output_tokens=total.get("output_tokens"),
                    reasoning_tokens=total.get("reasoning_output_tokens"),
                    source=SESSION_SOURCE,
                )
            )
    return {
        "sessions": len(sessions),
        "codex_versions": sorted(versions),
        "approval_policies": sorted(policies),
        "unconfined_turns": unconfined,
        "escalation_requests": escalations,
        "usage": usage,
    }


def _unconfined(turn: dict[str, Any], *, held_out: Path, evaluator: Path) -> str | None:
    sandbox = turn.get("sandbox_policy")
    if not isinstance(sandbox, dict) or sandbox.get("type") in (None, "danger-full-access"):
        return f"sandbox {sandbox!r}"
    if sandbox.get("network_access"):
        return "network access"
    profile = turn.get("permission_profile")
    entries = (profile or {}).get("file_system", {}).get("entries", []) if isinstance(profile, dict) else []
    denied = {
        entry.get("path", {}).get("path")
        for entry in entries
        if isinstance(entry, dict) and entry.get("access") == "deny"
    }
    missing = [str(path) for path in (held_out, evaluator) if str(path) not in denied]
    if missing:
        return f"permission profile does not deny {', '.join(missing)}"
    return None


def finalize(layout: RunLayout, *, allow_pending: bool = False) -> dict[str, Any]:
    """Write the run's final records and audit; returns the summary shown to the user.

    ``allow_pending`` finalizes even with harness work unanswered: the unattended driver
    has stopped the harness, which cancelled that work. The audit lists it.
    """
    prepared = load_prepared(layout)
    config = load_config(layout.harness_config)
    still_running = pending_work(config)
    if still_running and not allow_pending:
        raise RuntimeError(
            "The harness still has work in hand: " + "; ".join(still_running) + ". Wait for it, or stop "
            "`experimenter codex serve` (which cancels it), then finalize again."
        )
    run_dir = layout.run_dir
    records_dir = run_dir / "candidates"
    records_dir.mkdir(parents=True, exist_ok=True)
    candidates: dict[str, Candidate] = {}
    unreadable: list[str] = []
    for path in sorted(records_dir.glob("agent-*.json")):
        try:
            candidate = _load_candidate(path)
            validate_candidate_label(candidate.label)
        except ValueError:
            unreadable.append(path.stem)
            continue
        artifact = layout.agents_root / candidate.label
        if not artifact.is_dir():
            unreadable.append(path.stem)
            continue
        candidates[candidate.label] = candidate.model_copy(
            update={"artifact": ResourceRef(uri=artifact.resolve().as_uri(), description=candidate.description)}
        )

    run_path = run_dir / "run.json"
    loop_run: dict[str, Any] = {}
    if run_path.is_file():
        try:
            loop_run = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loop_run = {}
    run_id = str(loop_run.get("id") or uuid.uuid4())
    if "agent-0" not in candidates:
        candidates["agent-0"] = _baseline(run_id, layout.agents_root / "agent-0")

    loop_winner = loop_run.get("winner_agent")
    if loop_run.get("status") == "completed" and loop_winner in candidates:
        winner, selection = str(loop_winner), "selected by the loop"
    else:
        measured = [c for c in candidates.values() if _validation_reward(c) is not None]
        best = max(measured, key=lambda c: (_validation_reward(c), [-n for n in _label_order(c)])) if measured else None
        winner = best.label if best is not None else "agent-0"
        selection = "selected by finalize's fallback (best validation reward, oldest first)"
    for label, candidate in candidates.items():
        _write_entity(records_dir / f"{label}.json", candidate)

    sessions = session_audit(layout.codex_home, held_out=layout.held_out, evaluator=layout.evaluator)
    reviews = review_audit(layout.output, config.state_root)
    audit = {
        "harness": {
            **reviews,
            "evaluations_used": EvaluationLedger(config.state_root).used(),
            "unfinished_at_finalize": still_running,
        },
        "codex": {key: value for key, value in sessions.items() if key != "usage"},
    }
    write_json_atomically(run_dir / "audit.json", audit)

    recorded = loop_run.get("runtime_metadata")
    loop_metadata: dict[str, Any] = recorded if isinstance(recorded, dict) else {}
    stop_reason = loop_metadata.get("stop_reason") if isinstance(loop_metadata.get("stop_reason"), str) else None
    completion = f"stopped: {stop_reason}" if stop_reason else "did not record a stop reason"
    summary = f"Experimenter Codex run {completion}; {winner} {selection}."
    if unreadable:
        summary += f" Records that could not be used: {', '.join(unreadable)}."
    if sessions["unconfined_turns"]:
        summary += f" WARNING: {len(sessions['unconfined_turns'])} Codex turns ran unconfined; see audit.json."
    runtime_metadata: dict[str, DataValue] = {
        # What the loop recorded (its stop reason among it), then the audit's counts.
        **{key: value for key, value in loop_metadata.items() if isinstance(value, (str, int, float, bool))},
        "codex_sessions": sessions["sessions"],
        "codex_versions": ", ".join(sessions["codex_versions"]),
        "approval_policies": ", ".join(sessions["approval_policies"]),
        "unconfined_turns": len(sessions["unconfined_turns"]),
        "escalation_requests": len(sessions["escalation_requests"]),
        "harness_reviews": reviews["harness_reviews"],
    }
    settings = prepared.get("config") or {}
    if isinstance(settings.get("max_candidates"), int):
        # NOOA reports a candidate-limited run in candidates: the built ones, the baseline excluded.
        progress = (sum(label != "agent-0" for label in candidates), settings["max_candidates"], "candidate")
    else:
        progress = (_rounds(loop_run), settings.get("max_rounds"), "round")
    run = ExperimentRun(
        id=run_id,
        agent=str(prepared.get("agent") or layout.agents_root / "agent-0"),
        config_snapshot=settings,
        strategy=STRATEGY,
        status="completed",
        progress_completed=progress[0],
        progress_total=progress[1],
        progress_unit=progress[2],
        progress_note=loop_run.get("progress_note") if isinstance(loop_run.get("progress_note"), str) else None,
        runtime_metadata=runtime_metadata,
        winner_agent=winner,
        summary=summary,
    )
    run.usage = run.usage.with_observations(sessions["usage"])
    _write_entity(run_path, run)
    return {
        "summary": summary,
        "winner": winner,
        "winner_path": str(layout.agents_root / winner),
        "candidates": len(candidates),
        "audit": str(run_dir / "audit.json"),
    }


def _rounds(loop_run: dict[str, Any]) -> int:
    value = loop_run.get("progress_completed", loop_run.get("rounds_completed", 0))
    return value if isinstance(value, int) and value >= 0 else 0
