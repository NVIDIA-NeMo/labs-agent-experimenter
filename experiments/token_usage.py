# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic usage accounting for submitted experiment artifacts."""

import hashlib
import json
from pathlib import Path
from typing import Any

TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_tokens")
DETAIL_TOKEN_KEYS = ("reasoning_tokens",)


def count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS):
        values = [value for row in rows if (value := count(row.get(key))) is not None]
        result[key] = sum(values) if values else None
    result["total_tokens"] = (
        result["input_tokens"] + result["output_tokens"]
        if result["input_tokens"] is not None and result["output_tokens"] is not None
        else None
    )
    result["covered"] = sum(all(count(row.get(key)) is not None for key in TOKEN_KEYS[:2]) for row in rows)
    result["observed"] = len(rows)
    return result


def canonical_usage(raw: dict[str, Any]) -> dict[str, Any]:
    context = raw.get("agent_result")
    contexts = (
        [context]
        if isinstance(context, dict)
        else [
            step["agent_result"]
            for step in raw.get("step_results") or []
            if isinstance(step, dict) and isinstance(step.get("agent_result"), dict)
        ]
    )
    return aggregate(
        [{key: count(item.get("n_" + key)) for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS)} for item in contexts]
    )


def trace_usage(paths: list[Path]) -> tuple[list[dict[str, Any]], int]:
    """Read evaluation-trace LLM counts without depending on the optimizer package."""
    spans: dict[tuple[str, str], dict[str, Any]] = {}
    failures = 0
    for path in sorted(paths):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    payload = json.loads(line)
                except (ValueError, UnicodeError):
                    failures += 1
                    continue
                if not isinstance(payload, dict):
                    failures += 1
                    continue
                for resource in payload.get("resourceSpans", []):
                    for scope in resource.get("scopeSpans", []):
                        for span in scope.get("spans", []):
                            attrs = {
                                item["key"]: next(iter(item.get("value", {}).values()), None)
                                for item in span.get("attributes", [])
                            }
                            if attrs.get("openinference.span.kind") != "LLM" and span.get("name") != "acompletion":
                                continue
                            identity = (span.get("traceId"), span.get("spanId"))
                            if not all(identity):
                                failures += 1
                                continue
                            row = {"model": str(attrs.get("llm.model_name") or "Unknown model")}
                            for key, attr in zip(
                                TOKEN_KEYS,
                                (
                                    "llm.token_count.prompt",
                                    "llm.token_count.completion",
                                    "llm.token_count.prompt_details.cache_read",
                                ),
                                strict=True,
                            ):
                                value = attrs.get(attr)
                                if isinstance(value, str) and value.isdecimal():
                                    value = int(value)
                                row[key] = count(value)
                            previous = spans.get(identity)
                            if previous and previous != row:
                                failures += 1
                            else:
                                spans[identity] = row
    return list(spans.values()), failures


def codex_usage(path: Path) -> tuple[dict[str, Any] | None, int]:
    """Aggregate Codex CLI turns or the latest cumulative app-server thread counts."""
    rows = []
    threads: dict[str, dict[str, int | None]] = {}
    failures = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                failures += 1
                continue
            if not isinstance(event, dict):
                continue
            if event.get("method") == "thread/tokenUsage/updated":
                params = event.get("params")
                if not isinstance(params, dict):
                    failures += 1
                    continue
                thread = params.get("threadId")
                usage = params.get("tokenUsage")
                total = usage.get("total") if isinstance(usage, dict) else None
                if not isinstance(thread, str) or not thread or not isinstance(total, dict):
                    failures += 1
                    continue
                threads[thread] = {
                    "input_tokens": count(total.get("inputTokens")),
                    "output_tokens": count(total.get("outputTokens")),
                    "cache_tokens": count(total.get("cachedInputTokens")),
                    "reasoning_tokens": count(total.get("reasoningOutputTokens")),
                }
                continue
            if event.get("type") != "turn.completed":
                continue
            usage = event.get("usage")
            if not isinstance(usage, dict):
                failures += 1
                continue
            rows.append(
                {
                    "input_tokens": count(usage.get("input_tokens")),
                    "output_tokens": count(usage.get("output_tokens")),
                    "cache_tokens": count(usage.get("cache_read_input_tokens", usage.get("cached_input_tokens"))),
                    "reasoning_tokens": count(usage.get("reasoning_output_tokens")),
                }
            )
    if threads:
        rows = list(threads.values())
    if not rows:
        return None, failures
    total = aggregate(rows)
    return {
        **{key: total[key] for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS, "total_tokens")},
        "source": "codex app-server JSONL" if threads else "codex JSONL",
        "calls": {"observed": len(rows), "covered": total["covered"]},
        "trace_errors": failures,
    }, failures


def trial_usage(path: Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    usage = canonical_usage(raw)
    source = "harbor"
    if metadata:
        for key in TOKEN_KEYS:
            value = count(metadata.get("n_" + key))
            if value is not None:
                usage[key] = value
                source = "trial metadata / harbor"
    failures = 0
    calls = None
    if usage["covered"] != usage["observed"] or not usage["observed"]:
        traces = sorted((path.parent / "artifacts").glob("**/traces/*.jsonl"))
        rows, failures = trace_usage(traces)
        fallback = aggregate(rows)
        if rows:
            for key in TOKEN_KEYS:
                if usage[key] is None:
                    usage[key] = fallback[key]
            source = "harbor + trace" if usage["covered"] else "trace"
            calls = {"observed": len(rows), "covered": fallback["covered"]}
    tokens = {key: usage[key] for key in TOKEN_KEYS}
    return {
        **tokens,
        "reasoning_tokens": usage["reasoning_tokens"],
        "total_tokens": aggregate([tokens])["total_tokens"],
        "source": source,
        "calls": calls,
        "trace_errors": failures,
    }


def autosaddler_stage(cycle_name: str) -> str:
    """Classify an AutoSaddler cycle without inferring more than its durable name records."""
    name = cycle_name.lower()
    if "smoke" in name or "subset" in name or "train_before" in name:
        return "smoke/subset"
    if "validation" in name:
        return "validation"
    if "train_after" in name or "train" in name:
        return "train"
    return "unattributed evaluation"


def _codex_usage_row(raw: dict[str, Any]) -> dict[str, int | None]:
    return {
        "input_tokens": count(raw.get("input_tokens")),
        "output_tokens": count(raw.get("output_tokens")),
        "cache_tokens": count(raw.get("cache_read_input_tokens", raw.get("cached_input_tokens"))),
        "reasoning_tokens": count(raw.get("reasoning_output_tokens")),
    }


def autosaddler_optimizer_usage(
    paths: list[Path], fallback_model: str | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Collect unique AutoSaddler optimizer sessions from persisted phase JSON."""
    sessions: dict[tuple[str, str, str], dict[str, Any]] = {}
    failures = 0
    for path in sorted(paths):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            failures += 1
            continue
        if not isinstance(raw, dict):
            failures += 1
            continue
        phase = raw.get("session_type")
        if not isinstance(phase, str) or phase not in {"patch", "reflection", "selection"}:
            phase = path.stem.rpartition("_")[2]
        iteration = raw.get("iteration")
        candidate_idx = raw.get("candidate_idx")
        identity = (
            phase,
            str(iteration) if iteration is not None else path.stem,
            str(candidate_idx) if candidate_idx is not None else path.stem,
        )
        usage = raw.get("usage")
        if usage is None:
            calls: list[dict[str, Any]] = []
        elif isinstance(usage, list):
            calls = [item for item in usage if isinstance(item, dict)]
            failures += len(usage) - len(calls)
        else:
            calls = []
            failures += 1
        total = aggregate([_codex_usage_row(item) for item in calls])
        row = {
            "id": hashlib.sha256(f"autosaddler-optimizer:{':'.join(identity)}".encode()).hexdigest(),
            "stage": "optimizer",
            "optimizer_phase": phase,
            "candidate": None,
            "generation": iteration if isinstance(iteration, int) and not isinstance(iteration, bool) else None,
            "reference": False,
            "model": raw.get("model") if isinstance(raw.get("model"), str) else fallback_model,
            **{key: total[key] for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS, "total_tokens")},
            "source": "AutoSaddler Codex phase JSON",
            "calls": {"observed": len(calls), "covered": total["covered"]},
            "trace_errors": 0,
        }
        previous = sessions.get(identity)
        if previous is not None and previous != row:
            failures += 1
            if row["calls"]["covered"] > previous["calls"]["covered"] or (
                row["calls"]["covered"] == previous["calls"]["covered"]
                and row["calls"]["observed"] > previous["calls"]["observed"]
            ):
                sessions[identity] = row
            continue
        sessions[identity] = row
    return list(sessions.values()), failures


def _live_roots(iteration: Path) -> list[Path]:
    candidates = [
        iteration / "experiment/eval-and-optimize",
        iteration / "experiment/openshell-live/eval-and-optimize",
    ]
    return [path for path in candidates if path.is_dir()]


def _trial_identity(raw: dict[str, Any], path: Path) -> str:
    identity = raw.get("id")
    if isinstance(identity, str) and identity:
        return identity
    if raw:
        return hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest()
    return str(path.resolve())


def _record_trial_row(rows: list[dict[str, Any]], seen: dict[str, int], identity: str, row: dict[str, Any]) -> None:
    """Keep one execution while filling missing usage from a richer duplicate export."""
    index = seen.get(identity)
    if index is None:
        seen[identity] = len(rows)
        rows.append(row)
        return
    existing = rows[index]
    filled = False
    for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS):
        if existing.get(key) is None and row.get(key) is not None:
            existing[key] = row[key]
            filled = True
    if filled:
        existing["total_tokens"] = aggregate([existing])["total_tokens"]
        existing["source"] = row["source"]
        existing["calls"] = row["calls"]
        existing["trace_errors"] = row["trace_errors"]


def optimizer_usage_row(model: str, record: dict[str, Any]) -> dict[str, Any]:
    """Project one model subtotal from run-owned optimizer usage."""
    if not model:
        raise ValueError("Optimizer usage must identify its model")
    for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS):
        if record.get(key) is not None and count(record[key]) is None:
            raise ValueError(f"Invalid optimizer usage count: {key}")
    input_tokens = record.get("input_tokens")
    output_tokens = record.get("output_tokens")
    cache_tokens = record.get("cache_tokens")
    if cache_tokens is not None and input_tokens is not None and cache_tokens > input_tokens:
        raise ValueError("Cached input cannot exceed input tokens")
    reasoning_tokens = record.get("reasoning_tokens")
    if reasoning_tokens is not None and output_tokens is not None and reasoning_tokens > output_tokens:
        raise ValueError("Reasoning output cannot exceed output tokens")
    row = {key: record.get(key) for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS)}
    row["id"] = hashlib.sha256(f"optimizer:{model}".encode()).hexdigest()
    row["model"] = model
    row["stage"] = "optimizer"
    row["source"] = "run usage"
    row["reference"] = False
    row["total_tokens"] = (
        input_tokens + output_tokens if input_tokens is not None and output_tokens is not None else None
    )
    row["calls"] = {
        "observed": 1,
        "covered": int(input_tokens is not None and output_tokens is not None),
    }
    return row


def collect_baseline_usage(family: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Recover standalone baseline executions against the published config and summary."""
    if record.get("optimization"):
        raise ValueError("Expected a standalone baseline record")
    pins = {
        family / "resolved-config.yaml": "resolved_config_sha256",
        family / "baseline/summary.json": "summary_sha256",
    }
    provenance = {}
    for path, key in pins.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["artifacts"][key]:
            raise ValueError(f"Submitted baseline differs from usage source: {key}")
        provenance[str(path.relative_to(family))] = digest
    manifests = record["experiment"]["resolved_config"]["task_ids"]
    memberships: dict[str, str] = {}
    for split, tasks in manifests.items():
        for task in tasks:
            if task in memberships:
                raise ValueError("Baseline split membership must be unambiguous")
            memberships[task] = split
    rows = []
    seen: dict[str, int] = {}
    observed: dict[str, set[str]] = {split: set() for split in manifests}
    for path in sorted((family / "baseline/results").glob("**/result.json")):
        raw = json.loads(path.read_text())
        if not raw.get("trial_name"):
            continue
        task = Path(raw["config"]["task"]["path"]).name
        if task not in memberships:
            raise ValueError("Saved baseline trial is outside the published task manifest")
        split = memberships[task]
        identity = _trial_identity(raw, path)
        if identity in seen and rows[seen[identity]]["task_id"] != task:
            raise ValueError("Conflicting baseline execution identity")
        observed[split].add(identity)
        _record_trial_row(
            rows,
            seen,
            identity,
            {
                "id": hashlib.sha256(identity.encode()).hexdigest(),
                "trial_id": raw["trial_name"],
                "task_id": task,
                "stage": split,
                "candidate": None,
                "generation": None,
                "reference": False,
                "model": record["run"]["model"],
                "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                **trial_usage(path),
            },
        )
    for split, evaluation in record["results"]["splits"].items():
        expected = evaluation["observed_trials"]
        if len(observed.get(split, set())) != expected:
            raise ValueError(f"Expected {expected} recorded baseline trials in {split}")
    ledger = {
        "version": 1,
        "coverage": "partial",
        "rows": rows,
        "sources_sha256": provenance,
        "note": (
            "Standalone baseline executions recovered from the hash-verified original config, "
            "summary and trial artifacts. Split membership follows the published task manifest; "
            "copied execution IDs are counted once. Missing counts remain unknown. Trace and "
            "verifier completeness cannot be established; estimates cover recorded usage only."
        ),
    }
    validate_usage(ledger)
    return ledger


def restore_usage(record: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Reuse a historical extraction only when its published executions still match."""
    if record["run"]["id"] != previous["run"]["id"]:
        raise ValueError("Recovered usage belongs to a different submission")
    current = record["optimization"]
    old = previous["optimization"]
    for key in ("run_id", "iteration", "winner", "baseline", "sources_sha256"):
        if current[key] != old[key]:
            raise ValueError(f"Recovered usage has different publication evidence: {key}")
    candidates = {candidate["id"]: candidate for candidate in current["candidates"]}
    for candidate in old["candidates"]:
        match = candidates.get(candidate["id"])
        if match is None or match["round"] != candidate["round"]:
            raise ValueError("Recovered usage has different candidate history")
        for split, evaluation in candidate["evaluations"].items():
            target = match["evaluations"].get(split)
            if target is None or target.get("score") != evaluation.get("score"):
                raise ValueError("Recovered usage has different evaluation scores")
            if {task["trial_id"] for task in evaluation["tasks"]} != {task["trial_id"] for task in target["tasks"]}:
                raise ValueError("Recovered usage has different evaluation executions")
    ledger = json.loads(json.dumps(previous["usage"]))
    ledger["restored_from"] = {
        "run_id": previous["run"]["id"],
        "record_digest": previous["artifacts"]["record_digest"],
        "note": "Existing historical extraction; native source hashes and published executions match.",
    }
    if record["run"].get("model") == "openai/deepseek-ai/DeepSeek-V4-Flash-0731":
        ledger["unpriced_model_reasons"] = {
            record["run"][
                "model"
            ]: "Historical locally served AUT; hardware cost and an equivalent token rate are unavailable."
        }
    # A later hosted baseline is separate evidence, not spend from the historic
    # local-serving optimization. Keep its available counts as references only.
    baseline_model = record.get("source", {}).get("baseline_test_model")
    baseline = candidates.get(current["baseline"], {})
    if baseline_model:
        for task in baseline.get("evaluations", {}).get("test", {}).get("tasks", []):
            counts = {key: count(task.get(key)) for key in TOKEN_KEYS}
            ledger["rows"].append(
                {
                    "id": hashlib.sha256(f"retrospective-baseline:{task['trial_id']}".encode()).hexdigest(),
                    "trial_id": task["trial_id"],
                    "stage": "baseline test",
                    "candidate": current["baseline"],
                    "generation": None,
                    "reference": True,
                    "model": baseline_model,
                    **counts,
                    "total_tokens": aggregate([counts])["total_tokens"],
                    "source": "published retrospective baseline trial evidence",
                    "calls": None,
                    "trace_errors": 0,
                }
            )
    ledger["note"] += (
        " Restored from the earlier extraction against matching native source hashes and execution IDs. "
        "The historical locally served AUT model has no verified token-price mapping; its hardware "
        "cost remains unavailable. A later hosted baseline is a reference excluded from run totals."
    )
    validate_usage(ledger)
    return ledger


def collect_usage(family: Path, iteration: Path, record: dict[str, Any]) -> dict[str, Any]:
    optimization = record["optimization"]
    live_roots = _live_roots(iteration)
    live = next(
        (
            root
            for root in live_roots
            if (root / "run.json").is_file()
            and json.loads((root / "run.json").read_text()).get("id") == optimization["run_id"]
        ),
        None,
    )
    if live is None:
        raise ValueError("Usage artifact does not match the submitted optimization run")
    run = json.loads((live / "run.json").read_text())
    for relative, digest in optimization.get("sources_sha256", {}).items():
        path = (family / relative).resolve()
        if not path.is_relative_to(family.resolve()):
            raise ValueError("Invalid source path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Submitted snapshot differs from usage source: {relative}")
    stages = {}
    trial_metadata = {}
    worktree_candidates = {}
    for live_root in live_roots:
        for path in (live_root / "candidates").glob("*.json"):
            candidate = json.loads(path.read_text())
            for reward in candidate.get("rewards", {}).values():
                for trial in reward.get("trials", []):
                    trial_metadata[trial.get("id")] = trial.get("metadata", {})
            worktree = (candidate.get("generated_from") or {}).get("payload", {}).get("autosaddler_worktree")
            if isinstance(worktree, str):
                worktree_candidates[Path(worktree).name] = candidate.get("label")
    generations = {}
    for candidate in optimization["candidates"]:
        generations[candidate["id"]] = candidate["round"]
        for split, evaluation in candidate["evaluations"].items():
            for task in evaluation["tasks"]:
                stages[task["trial_id"]] = split
    unexported_trials = set()
    if optimization.get("kind") == "coding-agent-control":
        summary_roots = {live_root.parent / "coding-agent-evaluations" for live_root in live_roots}
        summary_roots.add(iteration / "experiment/openshell-live/coding-agent-evaluations")
        for summary_root in sorted(summary_roots):
            for path in sorted(summary_root.glob("*.json")):
                split = path.stem.rpartition("-")[2]
                if split not in {"train", "validation", "test"}:
                    continue
                evaluation = json.loads(path.read_text())
                for trial in evaluation.get("trials", []):
                    trial_id = trial["id"]
                    if trial_id not in stages:
                        stages[trial_id] = split
                        unexported_trials.add(trial_id)
                    if trial.get("metadata"):
                        trial_metadata[trial_id] = trial["metadata"]
    rows = []
    seen: dict[str, int] = {}
    roots = [
        *((live_root / "results", "evaluation", False) for live_root in live_roots),
        (iteration / "winner/heldout-results", "winner test", False),
        (iteration / "baseline/heldout-results", "baseline test", False),
        (iteration / "baseline-agent0/heldout-results", "baseline test", False),
        (family / "baseline/results", "baseline evaluation", True),
    ]
    for root, default_stage, reference in roots:
        for path in sorted(root.glob("**/result.json")):
            raw = json.loads(path.read_text())
            if not raw.get("trial_name"):
                continue
            identity = _trial_identity(raw, path)
            trial = raw["trial_name"]
            candidate = None
            stage = default_stage
            if any(root == live_root / "results" for live_root in live_roots):
                folder = path.relative_to(root).parts[0]
                candidate = folder.split("-train")[0].split("-validation")[0].split("-test")[0]
                stage = stages.get(trial) or (
                    "smoke/subset" if "-train-subset-" in folder else "unattributed evaluation"
                )
                if trial in unexported_trials:
                    # A control may edit one working tree between invocations.
                    # Saved split evidence does not identify an exported revision.
                    candidate = None
            elif default_stage == "winner test":
                candidate = optimization.get("winner")
            elif default_stage == "baseline test":
                candidate = optimization.get("baseline")
            _record_trial_row(
                rows,
                seen,
                identity,
                {
                    "id": hashlib.sha256(str(identity).encode()).hexdigest(),
                    "trial_id": trial,
                    "stage": stage,
                    "candidate": candidate,
                    "generation": generations.get(candidate),
                    "reference": reference,
                    "model": record["run"].get("model"),
                    **trial_usage(path, trial_metadata.get(trial)),
                },
            )
    cycle_roots = [live_root / "autosaddler/cycles" for live_root in live_roots]
    for cycle_root in cycle_roots:
        for path in sorted(cycle_root.glob("**/result.json")):
            raw = json.loads(path.read_text())
            trial = raw.get("trial_name")
            if not isinstance(trial, str) or not trial:
                continue
            identity = _trial_identity(raw, path)
            relative = path.relative_to(cycle_root)
            cycle_name = relative.parts[0]
            candidate = None
            candidate_path = cycle_root / cycle_name / "candidate.json"
            if candidate_path.is_file():
                candidate_raw = json.loads(candidate_path.read_text())
                worktree = candidate_raw.get("__autosaddler_worktree__")
                if isinstance(worktree, str):
                    candidate = worktree_candidates.get(Path(worktree).name)
                    if candidate is None and Path(worktree).name == "seed":
                        candidate = optimization.get("baseline")
            _record_trial_row(
                rows,
                seen,
                identity,
                {
                    "id": hashlib.sha256(str(identity).encode()).hexdigest(),
                    "trial_id": trial,
                    "stage": autosaddler_stage(cycle_name),
                    "candidate": candidate,
                    "generation": generations.get(candidate),
                    "reference": False,
                    "model": record["run"].get("model"),
                    **trial_usage(path, trial_metadata.get(trial)),
                },
            )
    usage = run.get("usage") or {}
    optimizer_models = usage.get("models", {}) if isinstance(usage, dict) else {}
    optimizer_errors = 0
    if isinstance(optimizer_models, dict) and optimizer_models:
        rows.extend(optimizer_usage_row(model, item) for model, item in optimizer_models.items())
    else:
        # Legacy runs predate run-owned usage. Their durable artifacts are the
        # only available evidence, so these fallbacks are intentionally skipped
        # whenever a runtime subtotal exists.
        outer = iteration / "experiment/experimenter-traces"
        if not outer.is_dir():
            outer = iteration / "experiment/openshell-live/experimenter-traces"
        calls, errors = trace_usage(list(outer.glob("*.jsonl")))
        for model in sorted({row["model"] for row in calls}):
            selected = [row for row in calls if row["model"] == model]
            total = aggregate(selected)
            rows.append(
                {
                    "id": hashlib.sha256(model.encode()).hexdigest(),
                    "stage": "experimenter",
                    "candidate": None,
                    "generation": None,
                    "reference": False,
                    "model": model,
                    **{key: total[key] for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS, "total_tokens")},
                    "source": "trace",
                    "calls": {"observed": len(selected), "covered": total["covered"]},
                    "trace_errors": errors,
                }
            )
        phase_paths = [
            path
            for cycle_root in cycle_roots
            for suffix in ("patch", "reflection", "selection")
            for path in cycle_root.glob(f"**/*_{suffix}.json")
        ]
        optimizer_rows, optimizer_errors = autosaddler_optimizer_usage(
            phase_paths, optimization.get("models", {}).get("smart")
        )
        rows.extend(optimizer_rows)
        codex_log = live.parent / "coding-agent/codex.jsonl"
        if not codex_log.is_file():
            codex_log = iteration / "experiment/openshell-live/coding-agent/codex.jsonl"
        if optimization.get("kind") == "coding-agent-control" and codex_log.is_file():
            coding_usage, coding_errors = codex_usage(codex_log)
            optimizer_errors += coding_errors
            if coding_usage is not None:
                candidate = optimization.get("winner")
                model = optimization.get("models", {}).get("smart")
                rows.append(
                    {
                        "id": hashlib.sha256(f"coding-agent:{codex_log}".encode()).hexdigest(),
                        "stage": "coding-agent",
                        "candidate": candidate,
                        "generation": generations.get(candidate),
                        "reference": False,
                        "model": model,
                        **coding_usage,
                    }
                )
    return {
        "version": 1,
        "coverage": "partial",
        "artifact_errors": optimizer_errors,
        "rows": rows,
        "note": "Observed local artifact usage only; it is not provider billing. Coverage remains partial because artifact, trace, and verifier completeness cannot be proven. Cached input is included in input and reasoning output is included in output, so neither is added to recorded totals. Shared baseline references are excluded from run totals. Experimenter stages are not inferred from method names.",
    }


def attach_usage(record: dict[str, Any], usage: dict[str, Any]) -> None:
    record["usage"] = usage
    by_trial = {row["trial_id"]: row for row in usage["rows"] if row.get("trial_id")}
    by_id = {row["id"]: row for row in usage["rows"]}
    for candidate in record.get("optimization", {}).get("candidates", []):
        for evaluation in [*candidate["evaluations"].values(), *candidate.get("smoke", [])]:
            for task in evaluation["tasks"]:
                row = by_trial.get(task.get("trial_id")) or by_id.get(
                    hashlib.sha256(str(task.get("trial_id")).encode()).hexdigest()
                )
                if row:
                    task["usage"] = {
                        key: row.get(key) for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS, "total_tokens", "source")
                    }


def validate_usage(usage: dict[str, Any]) -> None:
    if not isinstance(usage, dict) or usage.get("version") != 1 or not isinstance(usage.get("rows"), list):
        raise ValueError("Invalid usage ledger")
    if count(usage.get("artifact_errors", 0)) is None:
        raise ValueError("Usage artifact error count must be a non-negative integer")
    unpriced_reasons = usage.get("unpriced_model_reasons", {})
    if not isinstance(unpriced_reasons, dict) or any(
        not isinstance(model, str) or not model or not isinstance(reason, str) or not reason.strip()
        for model, reason in unpriced_reasons.items()
    ):
        raise ValueError("Unpriced model reasons must identify models and explain the missing rate")
    seen = set()
    for row in usage["rows"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in seen:
            raise ValueError("Usage execution IDs must be unique strings")
        seen.add(row["id"])
        if row.get("budget_generation") is not None and count(row["budget_generation"]) is None:
            raise ValueError("Invalid budget generation")
        for key in (*TOKEN_KEYS, *DETAIL_TOKEN_KEYS, "total_tokens"):
            if row.get(key) is not None and count(row[key]) is None:
                raise ValueError(f"Invalid usage count: {key}")
        if row.get("total_tokens") != aggregate([row])["total_tokens"]:
            raise ValueError("Usage total must equal input plus output; cache is not additional")
        if (
            row.get("reasoning_tokens") is not None
            and row.get("output_tokens") is not None
            and row["reasoning_tokens"] > row["output_tokens"]
        ):
            raise ValueError("Reasoning output cannot exceed output tokens")
        if not isinstance(row.get("reference"), bool) or not isinstance(row.get("stage"), str):
            raise ValueError("Usage must identify its stage and reference status")
