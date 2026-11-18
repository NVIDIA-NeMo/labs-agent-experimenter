# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record and visualize durable summaries from reproducible experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, variance
from typing import Any, cast
from urllib.parse import unquote, urlsplit

from experiments.token_usage import (
    attach_usage,
    collect_baseline_usage,
    collect_usage,
    restore_usage,
    validate_usage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
DEFAULT_RESULTS_DIR = EXPERIMENTS_DIR / "results"
MAX_RESULT_BYTES = 16 * 1024 * 1024
MAX_TRACE_ANALYSIS_BYTES = 4 * 1024 * 1024
# A report is pruned to its cited evidence before the published limit applies,
# so the on-disk source may legitimately be far larger. This ceiling only keeps
# a pathological file from being read into memory.
MAX_TRACE_ANALYSIS_SOURCE_BYTES = 64 * 1024 * 1024
RESULT_GENERATOR_VERSION = 22

LEGACY_PROFILE_NAMES = {
    ("dabstep", "full"): "dabstep-nooa-super",
    ("gaia2", "nooa-nemotron-3-super-v3-full"): "gaia2-nooa-nemotron-3-super-v3",
}

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID = re.compile(r"^(?P<timestamp>\d{8}T\d{6}Z)-(?P<short_id>[0-9a-f]{8})$")
_STORAGE_COMPONENT = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SECRET_KEY = re.compile(r"(^|_)(api_key|token|password|secret|credential|access_key)($|_)", re.IGNORECASE)
_AUTHORIZATION_VALUE = re.compile(r"(?i)(\bauthorization\s*[:=]\s*)(?:bearer|basic)\s+[^\s,;]+")
_SECRET_ASSIGNMENT_VALUE = re.compile(
    r"""(?ix)
    ((?<!\w)["']?(?:api[_ -]?key|access[_ -]?key|token|password|secret|credential)["']?\s*[:=]\s*)
    (?!<redacted>)
    (?:"[^"]*"|'[^']*'|[^\s,;&]+)
    """
)
_EXCEPTION_LINE = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception):\s+.+$")
_LOCAL_PATH = re.compile(r"(?<![\w/])/(?:localhome|home|tmp)/[^\s\"'`(),:;]+")


class ResultError(ValueError):
    """A durable result or source artifact is invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ResultError(f"Cannot read {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ResultError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ResultError(f"{path} must contain a JSON object")
    return payload


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - exercised only outside the plugin environment
        raise ResultError("Recording artifacts requires PyYAML; run from the Experimenter uv environment") from error
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ResultError(f"Cannot read {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ResultError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ResultError(f"{path} must contain a YAML mapping")
    return payload


def _as_mapping(payload: object) -> dict[str, Any]:
    return cast(dict[str, Any], payload) if isinstance(payload, dict) else {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _redact_secrets(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            str(key): "<redacted>"
            if _SECRET_KEY.search(str(key))
            or (str(key) == "root" and isinstance(value, str) and Path(value).is_absolute())
            else _redact_secrets(value)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_redact_secrets(value) for value in payload]
    return payload


def _redact_publication_config(payload: Any) -> Any:
    redacted = _redact_secrets(payload)
    if isinstance(redacted, dict):
        return {
            str(key): "<redacted>"
            if str(key) == "source_family" and isinstance(value, str) and Path(value).is_absolute()
            else _redact_publication_config(value)
            for key, value in redacted.items()
        }
    if isinstance(redacted, list):
        return [_redact_publication_config(value) for value in redacted]
    return redacted


def _secret_values(payload: Any) -> set[str]:
    values: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if _SECRET_KEY.search(str(key)):
                if isinstance(value, (str, int, float)) and len(str(value)) >= 4:
                    values.add(str(value))
                continue
            values.update(_secret_values(value))
    elif isinstance(payload, list):
        for value in payload:
            values.update(_secret_values(value))
    return values


def _redact_diagnostic(text: object, secret_values: set[str]) -> str:
    redacted = _ANSI_ESCAPE.sub("", str(text or ""))
    for secret in sorted(secret_values, key=len, reverse=True):
        redacted = redacted.replace(secret, "<redacted>")
    redacted = _AUTHORIZATION_VALUE.sub(r"\1<redacted>", redacted)
    redacted = _SECRET_ASSIGNMENT_VALUE.sub(r"\1<redacted>", redacted)
    return _LOCAL_PATH.sub("<redacted-path>", redacted)


def _utc_iso(value: datetime | None = None) -> str:
    return (value or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_time(value: str | None, *, name: str) -> str | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ResultError(f"{name} must be an ISO-8601 timestamp: {value}") from error
    if parsed.tzinfo is None:
        raise ResultError(f"{name} must include a timezone: {value}")
    return _utc_iso(parsed)


def _repo_relative(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return None


def _reference_id(reference: object) -> str:
    return str(reference or "").partition("@")[0]


def _canonical_profile_name(benchmark: object, profile_name: object) -> str:
    benchmark_id = _reference_id(benchmark) or "unknown"
    profile = str(profile_name or "unknown-profile")
    if legacy := LEGACY_PROFILE_NAMES.get((benchmark_id, profile)):
        return legacy
    if profile.startswith(f"{benchmark_id}-"):
        return profile
    if benchmark_id == "tau2-bench":
        if profile.startswith("tau2-"):
            return profile
        if profile.startswith("banking-knowledge-"):
            return f"tau2-{profile}"
    return f"{benchmark_id}-{profile}"


def _result_path(results_dir: Path, benchmark: object, profile_name: object, run_id: str) -> Path:
    benchmark_id = _reference_id(benchmark) or "unknown"
    canonical_profile = _canonical_profile_name(benchmark, profile_name)
    for label, value in (("benchmark", benchmark_id), ("canonical profile", canonical_profile)):
        if not _STORAGE_COMPONENT.fullmatch(value):
            raise ResultError(f"{label} {value!r} cannot be used in a durable-result path")
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        raise ResultError(f"run id {run_id!r} must use <YYYYMMDDTHHMMSSZ>-<8 hex characters>")
    directory = f"{match['timestamp']}-{canonical_profile}-{match['short_id']}"
    return results_dir / benchmark_id / directory / "result.json"


def _resolve_pairing_paths(artifact_root: Path, pairing: dict[str, Any]) -> tuple[Path, Path]:
    recorded = pairing.get("result")
    if isinstance(recorded, str):
        recorded_path = Path(recorded)
        if recorded_path.is_file():
            summary_path = recorded_path.resolve()
            return summary_path, summary_path.parent.parent / "resolved-config.yaml"

    expected = (
        artifact_root
        / _reference_id(pairing.get("benchmark"))
        / str(pairing.get("profile") or "")
        / _reference_id(pairing.get("baseline"))
        / "baseline"
        / "summary.json"
    )
    if expected.is_file():
        return expected.resolve(), expected.parent.parent / "resolved-config.yaml"

    matches: list[tuple[Path, Path]] = []
    for config_path in artifact_root.rglob("resolved-config.yaml"):
        config = _read_yaml(config_path)
        benchmark = config.get("benchmark")
        baseline = config.get("baseline")
        if not isinstance(benchmark, dict) or not isinstance(baseline, dict):
            continue
        if (
            str(benchmark.get("id")) == _reference_id(pairing.get("benchmark"))
            and str(baseline.get("id")) == _reference_id(pairing.get("baseline"))
            and str(config.get("profile_name")) == str(pairing.get("profile"))
        ):
            summary_path = config_path.parent / "baseline" / "summary.json"
            if summary_path.is_file():
                matches.append((summary_path.resolve(), config_path.resolve()))
    if len(matches) != 1:
        raise ResultError(
            f"Could not uniquely relocate result for {pairing.get('benchmark')} / {pairing.get('baseline')} "
            f"under {artifact_root}; found {len(matches)} candidates"
        )
    return matches[0]


def _compact_metrics(payload: object) -> dict[str, Any]:
    mapping = _as_mapping(payload)
    if not mapping:
        return {}
    keys = (
        "expected_trials",
        "observed_trials",
        "missing_trials",
        "passes",
        "reward_sum",
        "mean_reward_over_expected",
        "mean_reward_excluding_errors",
        "elapsed_seconds",
        "harness_error_count",
        "cost_usd",
        "token_coverage",
        "aggregate_metrics",
    )
    compact = {key: mapping[key] for key in keys if key in mapping}
    tokens = mapping.get("tokens")
    if isinstance(tokens, dict):
        compact["tokens"] = {
            key: value
            for key in ("input_tokens", "output_tokens", "cache_tokens")
            if (value := tokens.get(key)) is not None
        }
    return compact


def _failure_diagnostic(
    error_payload: dict[str, Any], fallback: object, *, secret_values: set[str]
) -> tuple[str, str | None]:
    message = _redact_diagnostic(error_payload.get("message") or fallback or "Harness error", secret_values)
    traceback = _redact_diagnostic(error_payload.get("traceback") or "", secret_values)

    def select(source: str) -> tuple[str, str | None] | None:
        lines = [line.rstrip() for line in source.splitlines()]
        candidates = [index for index, line in enumerate(lines) if _EXCEPTION_LINE.fullmatch(line.strip())]
        candidates = [
            index
            for index in candidates
            if "Agent process failed with exit code" not in lines[index] and "get_model_cost_map.py" not in lines[index]
        ]
        if not candidates:
            return None
        index = candidates[-1]
        summary = lines[index].strip()[:1000]
        excerpt = "\n".join(
            line
            for line in lines[max(0, index - 5) : index + 1]
            if line.strip() and "get_model_cost_map.py" not in line and "remote model cost map" not in line
        )[-2500:]
        return summary, excerpt

    selected = select(message) or select(traceback)
    if selected is not None:
        return selected
    nonempty = [line.strip() for line in message.splitlines() if line.strip()]
    summary = nonempty[0][:1000] if nonempty else "Harness error"
    details = "\n".join(nonempty[:8])[:2500]
    return summary, details if details != summary else None


def _failure_summary(summary: dict[str, Any], *, secret_values: set[str]) -> list[dict[str, Any]]:
    joint = summary.get("joint")
    sources: list[tuple[str | None, object]] = []
    if isinstance(joint, dict) and isinstance(joint.get("harness_errors"), list):
        sources.append((None, joint["harness_errors"]))
    else:
        splits = summary.get("splits")
        if isinstance(splits, dict):
            for split, payload in splits.items():
                if isinstance(payload, dict):
                    sources.append((str(split), payload.get("harness_errors")))

    failures: list[dict[str, Any]] = []
    for default_split, entries in sources:
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            error = entry.get("error")
            error_payload = cast(dict[str, Any], error) if isinstance(error, dict) else {}
            message, details = _failure_diagnostic(error_payload, error, secret_values=secret_values)
            error_type = error_payload.get("type")
            failure = {
                "split": entry.get("split") or default_split,
                "task_id": entry.get("task_id"),
                "trial": entry.get("trial"),
                "type": _redact_diagnostic(error_type, secret_values) if error_type is not None else None,
                "message": message,
            }
            if details is not None:
                failure["details"] = details
            failures.append(failure)
    return failures


def _default_primary_metric(metrics: object) -> dict[str, Any]:
    values = _as_mapping(metrics)
    expected = values.get("expected_trials")
    observed = values.get("observed_trials")
    value = values.get("mean_reward_over_expected")
    aggregate_reward = value is None
    if value is None:
        value = _as_mapping(values.get("aggregate_metrics")).get("reward")
    numerator = values.get("reward_sum")
    harness_errors = values.get("harness_error_count", 0)
    if (
        value is None
        and isinstance(expected, int | float)
        and not isinstance(expected, bool)
        and expected > 0
        and observed == expected
        and harness_errors == expected
    ):
        # Harbor has no scored aggregate when every trial failed in the
        # harness. Those trials still belong in the experiment denominator and
        # contribute zero reward; omitting the split would inflate the joint
        # score and make repeated runs incomparable.
        value = 0.0
        numerator = 0
    if numerator is None and isinstance(value, int | float) and not isinstance(value, bool):
        if isinstance(expected, int | float) and not isinstance(expected, bool):
            scored_trials = expected
            if aggregate_reward:
                if isinstance(harness_errors, int | float) and not isinstance(harness_errors, bool):
                    scored_trials = max(0, expected - harness_errors)
                numerator = value * scored_trials
                if abs(numerator - round(numerator)) < 1e-9:
                    numerator = round(numerator)
                # Aggregate rewards exclude harness-error trials. Treat those
                # trials as zero reward when reporting a score over expected
                # trials, rather than manufacturing fractional task passes.
                value = numerator / expected if expected else None
            else:
                numerator = value * expected
    return {
        "id": "mean_reward_over_expected",
        "label": "Mean reward",
        "value": value,
        "numerator": numerator,
        "denominator": expected,
        "unit": "ratio",
        "adapter": "default_reward_v1",
        "measured_trials": observed,
        "expected_trials": expected,
        "source": "summary.json",
        "inputs_digest": None,
    }


def _trial_split(
    baseline_root: Path,
    trial_root: Path,
    *,
    task_splits: dict[str, str],
) -> str | None:
    """Find a trial's role from its Harbor task metadata."""
    trial = _read_json(trial_root / "result.json") if (trial_root / "result.json").is_file() else {}
    task_path = _as_mapping(_as_mapping(trial.get("config")).get("task")).get("path")
    task_id = Path(task_path).name if isinstance(task_path, str) else trial.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        task_name = trial.get("task_name")
        if isinstance(task_name, str) and task_name:
            task_id = task_name.rsplit("/", maxsplit=1)[-1]
    if isinstance(task_id, str) and task_id in task_splits:
        return task_splits[task_id]
    try:
        parts = trial_root.relative_to(baseline_root).parts
    except ValueError:
        return None
    return next((part.removesuffix("-results") for part in parts if part.endswith("-results")), None)


def _integer(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    integer = int(value)
    return integer if integer == value else None


def _digbench_primary_metrics(
    summary_path: Path,
    summary: dict[str, Any],
    *,
    task_splits: dict[str, str],
) -> dict[str, dict[str, Any]]:
    baseline_root = summary_path.parent
    trial_roots = {path.parent.parent for path in baseline_root.rglob("verifier/result.json")}
    trial_roots.update(path.parent.parent for path in baseline_root.rglob("agent/digbench_state.json"))
    observations: list[dict[str, Any]] = []
    for trial_root in sorted(trial_roots):
        verifier_path = trial_root / "verifier" / "result.json"
        state_path = trial_root / "agent" / "digbench_state.json"
        verifier = _read_json(verifier_path) if verifier_path.is_file() else {}
        state_payload = _read_json(state_path) if state_path.is_file() else {}
        state = _as_mapping(state_payload.get("state"))
        max_level = _integer(verifier.get("max_level")) or _integer(state.get("max_level"))
        levels_beaten = _integer(verifier.get("levels_beaten"))
        source = "verifier/result.json"
        if levels_beaten is None:
            current_level = _integer(state.get("level"))
            levels_beaten = max(0, current_level - 1) if current_level is not None else None
            source = "agent/digbench_state.json"
        if max_level is None or max_level <= 0 or levels_beaten is None:
            continue
        observations.append(
            {
                "split": _trial_split(baseline_root, trial_root, task_splits=task_splits),
                "levels_beaten": min(max(levels_beaten, 0), max_level),
                "max_level": max_level,
                "source": source,
                "input_files": tuple(path for path in (verifier_path, state_path) if path.is_file()),
            }
        )

    def aggregate(entries: list[dict[str, Any]], expected: object) -> dict[str, Any]:
        solved = sum(entry["levels_beaten"] for entry in entries)
        total = sum(entry["max_level"] for entry in entries)
        sources = sorted({entry["source"] for entry in entries})
        input_files = sorted({path for entry in entries for path in entry["input_files"]})
        inputs_digest = _json_digest(
            [{"path": path.relative_to(baseline_root).as_posix(), "sha256": _sha256(path)} for path in input_files]
        )
        return {
            "id": "levels_solved_ratio",
            "label": "Levels solved",
            "value": solved / total if total else None,
            "numerator": solved,
            "denominator": total,
            "unit": "ratio",
            "adapter": "digbench_levels_v1",
            "measured_trials": len(entries),
            "expected_trials": expected,
            "source": " + ".join(sources),
            "inputs_digest": inputs_digest,
        }

    metrics = {"joint": aggregate(observations, _as_mapping(summary.get("joint")).get("expected_trials"))}
    for split, split_summary in _as_mapping(summary.get("splits")).items():
        entries = [entry for entry in observations if entry["split"] == split]
        metrics[str(split)] = aggregate(entries, _as_mapping(split_summary).get("expected_trials"))
    return metrics


PrimaryMetricAdapter = Callable[..., dict[str, dict[str, Any]]]
PRIMARY_METRIC_ADAPTERS: dict[str, PrimaryMetricAdapter] = {"digbench": _digbench_primary_metrics}


def _primary_metrics(
    benchmark: str,
    summary_path: Path,
    summary: dict[str, Any],
    *,
    task_splits: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    adapter = PRIMARY_METRIC_ADAPTERS.get(_reference_id(benchmark))
    if adapter is not None:
        custom = adapter(summary_path, summary, task_splits=task_splits or {})
        if custom.get("joint", {}).get("value") is not None:
            return custom
    split_defaults = {
        str(split): _default_primary_metric(metrics) for split, metrics in _as_mapping(summary.get("splits")).items()
    }
    joint = _default_primary_metric(summary.get("joint"))
    if joint["value"] is None:
        weighted = [
            metric
            for metric in split_defaults.values()
            if isinstance(metric["value"], int | float)
            and not isinstance(metric["value"], bool)
            and isinstance(metric["denominator"], int | float)
            and not isinstance(metric["denominator"], bool)
        ]
        denominator = sum(metric["denominator"] for metric in weighted)
        if denominator:
            numerator = sum(metric["value"] * metric["denominator"] for metric in weighted)
            if abs(numerator - round(numerator)) < 1e-9:
                numerator = round(numerator)
            joint.update(
                value=numerator / denominator,
                numerator=numerator,
                denominator=denominator,
                measured_trials=sum(
                    metric["measured_trials"] for metric in weighted if isinstance(metric["measured_trials"], int)
                ),
                expected_trials=denominator,
            )
    defaults = {"joint": joint, **split_defaults}
    for metric in defaults.values():
        metric["inputs_digest"] = _sha256(summary_path)
    return defaults


def _synthesized_joint_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Build run-level coverage and reliability totals for legacy split-only summaries."""
    existing = _compact_metrics(summary.get("joint"))
    if existing:
        return existing

    splits = [value for value in _as_mapping(summary.get("splits")).values() if isinstance(value, dict)]
    joint: dict[str, Any] = {}
    for key in ("expected_trials", "observed_trials", "missing_trials", "harness_error_count", "elapsed_seconds"):
        values = [split.get(key) for split in splits]
        if values and all(isinstance(value, int | float) and not isinstance(value, bool) for value in values):
            joint[key] = sum(values)
    shared_elapsed = summary.get("shared_elapsed_seconds")
    if isinstance(shared_elapsed, int | float) and not isinstance(shared_elapsed, bool):
        joint["elapsed_seconds"] = shared_elapsed
        joint["elapsed_is_shared"] = True
    return joint


def _shared_baseline_joint(
    summary_path: Path, summary: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, Any], str] | None:
    """Recover unique-trial totals when a shared baseline has overlapping roles."""
    if "shared_elapsed_seconds" not in summary or isinstance(summary.get("joint"), dict):
        return None
    selections = [tasks for tasks in _as_mapping(config.get("task_ids")).values() if isinstance(tasks, list)]
    selected = [task for tasks in selections for task in tasks if isinstance(task, str)]
    task_ids = set(selected)
    if len(task_ids) == len(selected):
        return None
    attempts = _as_mapping(config.get("profile")).get("evaluation_attempts")
    if type(attempts) is not int or attempts < 1:
        raise ResultError("Overlapping shared baseline requires a positive evaluation_attempts setting")
    baseline_root = summary_path.parent.resolve()
    job = baseline_root / "results/baseline-full"
    if not job.resolve().is_relative_to(baseline_root) or not (job / "config.json").is_file():
        raise ResultError("Overlapping shared baseline requires its original baseline-full trial artifacts")
    paths = [job / "config.json", *sorted(job.glob("*/result.json"))]
    if any(not path.resolve().is_relative_to(baseline_root) for path in paths):
        raise ResultError("Shared baseline trial artifacts must stay inside their baseline directory")
    job_config = _read_json(paths[0])
    if job_config.get("n_attempts") != attempts:
        raise ResultError("Shared baseline attempt count does not match its resolved configuration")
    datasets = job_config.get("datasets")
    actual_tasks = (
        {
            task
            for dataset in datasets
            if isinstance(dataset, dict)
            for task in (dataset.get("task_names") or [])
            if isinstance(task, str)
        }
        if isinstance(datasets, list)
        else set()
    )
    if actual_tasks != task_ids:
        raise ResultError("Shared baseline task selection does not match its resolved configuration")
    trials: dict[str, dict[str, Any]] = {}
    for path in paths[1:]:
        trial = _read_json(path)
        name = trial.get("trial_name")
        if isinstance(name, str) and name.rsplit("__", 1)[0] in task_ids and trial.get("finished_at"):
            trials[name] = trial
    if any(sum(name.rsplit("__", 1)[0] == task for name in trials) > attempts for task in task_ids):
        raise ResultError("Shared baseline has more trials than its configured attempts")
    expected = len(task_ids) * attempts
    split_summaries = list(_as_mapping(summary.get("splits")).values())
    if (
        split_summaries
        and all(
            isinstance(split, dict)
            and split.get("observed_trials") == split.get("expected_trials")
            and split.get("missing_trials") == 0
            for split in split_summaries
        )
        and len(trials) != expected
    ):
        raise ResultError("Completed shared baseline is missing original trial artifacts")
    scored = []
    errors = 0
    for trial in trials.values():
        reward = _as_mapping(_as_mapping(trial.get("verifier_result")).get("rewards")).get("reward")
        if trial.get("exception_info") or isinstance(reward, bool) or not isinstance(reward, int | float):
            errors += 1
        elif not math.isfinite(reward):
            raise ResultError("Shared baseline reward must be finite")
        else:
            scored.append(float(reward))
    reward_sum = sum(scored)
    joint = {
        "expected_trials": expected,
        "observed_trials": len(trials),
        "missing_trials": max(0, expected - len(trials)),
        "harness_error_count": errors,
        "reward_sum": reward_sum,
        "mean_reward_over_expected": reward_sum / expected,
        "mean_reward_excluding_errors": reward_sum / len(scored) if scored else None,
        "elapsed_seconds": summary["shared_elapsed_seconds"],
        "elapsed_is_shared": True,
    }
    digest = _json_digest(
        [{"path": path.relative_to(baseline_root).as_posix(), "sha256": _sha256(path)} for path in paths]
    )
    return joint, digest


def _task_splits(config: dict[str, Any]) -> dict[str, str]:
    """Build the task-id-to-role mapping retained in every resolved config."""
    roles = _as_mapping(config.get("task_ids"))
    return {
        task_id: str(role)
        for role, task_ids in roles.items()
        if isinstance(task_ids, list)
        for task_id in task_ids
        if isinstance(task_id, str) and task_id
    }


def _comparison_key(config: dict[str, Any]) -> str:
    profile = _as_mapping(config.get("profile"))
    environment = _as_mapping(config.get("environment"))
    registry = _as_mapping(config.get("registry"))
    checkout = _as_mapping(config.get("experimenter_checkout"))
    contract = {
        "schema_version": 1,
        "benchmark": config.get("benchmark"),
        "registry_digests": registry.get("digests"),
        "task_ids": config.get("task_ids"),
        "evaluation_attempts": profile.get("evaluation_attempts"),
        "agent_timeout_multiplier": profile.get("agent_timeout_multiplier"),
        "allowed_hosts": config.get("allowed_hosts"),
        "inference_base_url": environment.get("INFERENCE_BASE_URL"),
        "experimenter_commit": checkout.get("commit"),
    }
    return _json_digest(contract)


def _status(pairing: dict[str, Any], summary: dict[str, Any], exit_code: int | None) -> tuple[str, str]:
    pairing_status = str(pairing.get("status") or "")
    if exit_code not in (None, 0) or pairing_status == "failed":
        return "failed", "failed"
    splits = summary.get("splits")
    metrics = list(splits.values()) if isinstance(splits, dict) else []
    complete = bool(metrics) and all(
        isinstance(metric, dict)
        and metric.get("expected_trials") == metric.get("observed_trials")
        and metric.get("missing_trials") == 0
        for metric in metrics
    )
    errors = sum(
        value
        for metric in metrics
        if isinstance(metric, dict) and isinstance((value := metric.get("harness_error_count")), int)
    )
    if not complete:
        return "partial", "incomplete"
    return "completed", "complete_with_errors" if errors else "complete"


def _safe_ci_metadata() -> dict[str, str]:
    fields = {
        "pipeline_url": "CI_PIPELINE_URL",
        "job_url": "CI_JOB_URL",
        "project_url": "CI_PROJECT_URL",
        "commit_sha": "CI_COMMIT_SHA",
        "merge_request_iid": "CI_MERGE_REQUEST_IID",
    }
    return {key: value for key, name in fields.items() if (value := os.environ.get(name))}


PUBLIC_REPOSITORY_URL = "https://github.com/NVIDIA-NeMo/labs-agent-experimenter"


def _repository_url() -> str:
    """Return the CI project URL on GitLab or GitHub, else the public repository."""
    if url := os.environ.get("CI_PROJECT_URL"):
        return url
    server, repository = os.environ.get("GITHUB_SERVER_URL"), os.environ.get("GITHUB_REPOSITORY")
    if server and repository:
        return f"{server.rstrip('/')}/{repository}"
    return PUBLIC_REPOSITORY_URL


def _find_existing(results_dir: Path, record_digest: str) -> Path | None:
    if not results_dir.exists():
        return None
    for path in results_dir.rglob("result.json"):
        try:
            payload = _read_json(path)
        except ResultError:
            continue
        artifacts = payload.get("artifacts")
        if isinstance(artifacts, dict) and artifacts.get("record_digest") == record_digest:
            return path
    return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if len(serialized.encode("utf-8")) > MAX_RESULT_BYTES:
        raise ResultError(f"Durable result exceeds the {MAX_RESULT_BYTES}-byte limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)


def _serialized_trace_analysis(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if len(serialized.encode("utf-8")) > MAX_TRACE_ANALYSIS_BYTES:
        raise ResultError(f"Trace analysis exceeds the {MAX_TRACE_ANALYSIS_BYTES}-byte limit")
    return serialized


def _trace_analysis(artifact_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    path = artifact_root / "trace_analysis.json"
    if not path.is_file():
        return None, None
    if path.stat().st_size > MAX_TRACE_ANALYSIS_SOURCE_BYTES:
        raise ResultError(f"{path} exceeds the {MAX_TRACE_ANALYSIS_SOURCE_BYTES}-byte source limit")
    payload = _read_json(path)
    if payload.get("schema_version") != 1:
        raise ResultError(f"{path}: schema_version must be 1")
    if payload.get("status") not in {"completed", "partial"}:
        raise ResultError(f"{path}: status must be completed or partial")
    for key in ("source", "summary", "coverage"):
        if not isinstance(payload.get(key), dict):
            raise ResultError(f"{path}: {key} must be an object")
    findings = payload.get("findings")
    if not isinstance(findings, list):
        raise ResultError(f"{path}: findings must be an array")
    evidence_catalog = payload.get("evidence_catalog")
    catalog_refs: set[int] | None = None
    catalog_evidence: dict[int, dict[str, Any]] | None = None
    if evidence_catalog is not None:
        if not isinstance(evidence_catalog, list):
            raise ResultError(f"{path}: evidence_catalog must be an array")
        catalog_refs = set()
        catalog_evidence = {}
        for index, candidate in enumerate(evidence_catalog):
            candidate_map = _as_mapping(candidate)
            reference = candidate_map.get("ref")
            evidence_map = _as_mapping(candidate_map.get("evidence"))
            trace_reference = evidence_map.get("trace")
            if isinstance(reference, bool) or not isinstance(reference, int) or reference < 1:
                raise ResultError(f"{path}: evidence_catalog[{index}].ref must be a positive integer")
            if reference in catalog_refs:
                raise ResultError(f"{path}: evidence_catalog contains duplicate references")
            if not isinstance(trace_reference, str) or Path(trace_reference).is_absolute():
                raise ResultError(f"{path}: evidence_catalog[{index}] has an invalid trace")
            catalog_refs.add(reference)
            catalog_evidence[reference] = evidence_map
    issue_findings: list[dict[str, Any]] = []
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            raise ResultError(f"{path}: findings[{index}] must be an object")
        finding_map = _as_mapping(finding)
        if not isinstance(finding_map.get("is_issue"), bool):
            raise ResultError(f"{path}: findings[{index}].is_issue must be a boolean")
        evidence = finding_map.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ResultError(f"{path}: findings[{index}].evidence must be a non-empty array")
        for reference in evidence:
            reference_map = _as_mapping(reference)
            trace_reference = reference_map.get("trace")
            if not isinstance(trace_reference, str):
                raise ResultError(f"{path}: findings[{index}] has invalid evidence")
            if Path(trace_reference).is_absolute():
                raise ResultError(f"{path}: findings[{index}] contains an absolute trace path")
        evidence_refs = finding_map.get("evidence_refs")
        if catalog_refs is not None:
            if (
                not isinstance(evidence_refs, list)
                or not evidence_refs
                or any(isinstance(reference, bool) or not isinstance(reference, int) for reference in evidence_refs)
                or len(evidence_refs) != len(set(evidence_refs))
                or not set(evidence_refs).issubset(catalog_refs)
            ):
                raise ResultError(f"{path}: findings[{index}].evidence_refs is invalid")
            assert catalog_evidence is not None
            if [catalog_evidence[reference] for reference in evidence_refs] != [
                _as_mapping(reference) for reference in evidence
            ]:
                raise ResultError(f"{path}: findings[{index}] evidence does not match its references")
        if finding_map["is_issue"]:
            issue_findings.append(finding_map)
    summary = _as_mapping(payload["summary"])
    if summary.get("finding_count") != len(issue_findings):
        raise ResultError(f"{path}: summary.finding_count does not match actionable findings")
    for key in ("category_counts", "severity_counts"):
        counts = summary.get(key)
        if not isinstance(counts, dict) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts.values()
        ):
            raise ResultError(f"{path}: summary.{key} must contain non-negative integer counts")
        if sum(counts.values()) != len(issue_findings):
            raise ResultError(f"{path}: summary.{key} does not match actionable findings")
    subject_counts = summary.get("subject_counts")
    if subject_counts is not None:
        if not isinstance(subject_counts, dict) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in subject_counts.values()
        ):
            raise ResultError(f"{path}: summary.subject_counts must contain non-negative integer counts")
        if sum(subject_counts.values()) != len(issue_findings):
            raise ResultError(f"{path}: summary.subject_counts does not match actionable findings")
    coverage = _as_mapping(payload["coverage"])
    coverage_keys = (
        "extracted_candidate_count",
        "model_reviewed_candidate_count",
        "fallback_candidate_count",
        "accounted_candidate_count",
        "omitted_candidate_count",
    )
    if any(
        isinstance(coverage.get(key), bool) or not isinstance(coverage.get(key), int) or coverage[key] < 0
        for key in coverage_keys
    ):
        raise ResultError(f"{path}: coverage must contain non-negative integer counts")
    if (
        coverage["model_reviewed_candidate_count"] + coverage["fallback_candidate_count"]
        > coverage["accounted_candidate_count"]
    ):
        raise ResultError(f"{path}: coverage reviewed and fallback counts exceed accounted candidates")
    if coverage["accounted_candidate_count"] != coverage["extracted_candidate_count"]:
        raise ResultError(f"{path}: coverage does not account for every extracted candidate")
    if catalog_refs is None:
        if coverage["extracted_candidate_count"] != len(findings):
            raise ResultError(f"{path}: coverage does not match persisted findings")
    elif coverage["extracted_candidate_count"] < len(catalog_refs):
        raise ResultError(f"{path}: coverage accounts for fewer candidates than the evidence catalog holds")
    if coverage["omitted_candidate_count"] != 0:
        raise ResultError(f"{path}: coverage must not omit extracted candidates")
    serialized = json.dumps(payload, ensure_ascii=False)
    if _redact_diagnostic(serialized, set()) != serialized:
        raise ResultError(f"{path}: trace analysis contains an absolute local path or credential text")
    # The catalog doubles as the coverage ledger, so the analyser emits one entry
    # per extracted candidate even though findings cite only a handful. Publishing
    # every entry is what pushes a long run past the size limit, and the dashboard
    # only ever resolves entries by reference from a finding. Keep the cited
    # evidence; `coverage` still reports how many candidates were examined.
    if catalog_refs is not None:
        cited = {reference for finding in findings for reference in _as_mapping(finding).get("evidence_refs", [])}
        payload["evidence_catalog"] = [
            candidate for candidate in payload["evidence_catalog"] if _as_mapping(candidate).get("ref") in cited
        ]
    serialized = _serialized_trace_analysis(payload)
    return payload, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _compact_trace_analysis(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    source = _as_mapping(payload.get("source"))
    summary = _as_mapping(payload.get("summary"))
    coverage = _as_mapping(payload.get("coverage"))
    findings = [finding for finding in payload.get("findings", []) if isinstance(finding, dict)]
    issue_findings = [finding for finding in findings if finding.get("is_issue") is True]
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    issue_findings.sort(
        key=lambda finding: (
            severity_order.get(str(finding.get("severity")), 5),
            -float(finding.get("confidence") or 0),
            -int(finding.get("occurrences") or 0),
        )
    )
    top_findings = [
        {
            "id": finding.get("id"),
            "category": finding.get("category"),
            "subject": finding.get("subject"),
            "evidence_basis": finding.get("evidence_basis"),
            "severity": finding.get("severity"),
            "confidence": finding.get("confidence"),
            "summary": finding.get("summary"),
            "occurrences": finding.get("occurrences"),
        }
        for finding in issue_findings[:5]
    ]
    return {
        "status": payload.get("status"),
        "headline": summary.get("headline"),
        "analyzed_agent_names": source.get("analyzed_agent_names", []),
        "discovered_trace_count": source.get("discovered_trace_count"),
        "analyzed_trace_count": source.get("analyzed_trace_count"),
        "failed_trace_count": source.get("failed_trace_count"),
        "finding_count": summary.get("finding_count"),
        "affected_trace_count": summary.get("affected_trace_count"),
        "error_mention_count": summary.get("error_mention_count"),
        "category_counts": summary.get("category_counts", {}),
        "subject_counts": summary.get("subject_counts", {}),
        "severity_counts": summary.get("severity_counts", {}),
        "extracted_candidate_count": coverage.get("extracted_candidate_count"),
        "model_reviewed_candidate_count": coverage.get("model_reviewed_candidate_count"),
        "fallback_candidate_count": coverage.get("fallback_candidate_count"),
        "omitted_candidate_count": coverage.get("omitted_candidate_count"),
        "top_findings": top_findings,
    }


def _write_trace_analysis(path: Path, payload: dict[str, Any]) -> None:
    serialized = _serialized_trace_analysis(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)


def validate_result(payload: dict[str, Any], *, path: Path | None = None) -> None:
    label = str(path) if path is not None else "result"
    if payload.get("schema_version") != 1:
        raise ResultError(f"{label}: schema_version must be 1")
    for key in ("run", "source", "experiment", "results", "artifacts"):
        if not isinstance(payload.get(key), dict):
            raise ResultError(f"{label}: {key} must be an object")
    resolved_config = payload["experiment"].get("resolved_config")
    if not isinstance(resolved_config, dict):
        raise ResultError(f"{label}: experiment.resolved_config must be an object")
    if _redact_secrets(resolved_config) != resolved_config:
        raise ResultError(f"{label}: experiment.resolved_config contains an unredacted credential field")
    failures = payload["results"].get("failures")
    if isinstance(failures, list):
        for failure in failures:
            if not isinstance(failure, dict):
                continue
            for field in ("type", "message", "details"):
                value = failure.get(field)
                if isinstance(value, str) and _redact_diagnostic(value, set()) != value:
                    raise ResultError(f"{label}: results.failures contains unredacted credential text")
    run = payload["run"]
    for key in ("id", "status", "capture_mode", "profile", "benchmark", "baseline", "comparison_key"):
        if not isinstance(run.get(key), str) or not run[key]:
            raise ResultError(f"{label}: run.{key} must be a non-empty string")
    if _RUN_ID.fullmatch(run["id"]) is None:
        raise ResultError(f"{label}: run.id must use <YYYYMMDDTHHMMSSZ>-<8 hex characters>")
    if run["status"] not in {"completed", "partial", "failed"}:
        raise ResultError(f"{label}: unsupported run.status {run['status']!r}")
    if run["capture_mode"] not in {"live", "backfill"}:
        raise ResultError(f"{label}: unsupported run.capture_mode {run['capture_mode']!r}")
    artifacts = payload["artifacts"]
    for key in ("record_digest", "summary_sha256", "resolved_config_sha256"):
        if not isinstance(artifacts.get(key), str) or not _SHA256.fullmatch(artifacts[key]):
            raise ResultError(f"{label}: artifacts.{key} must be a lowercase SHA-256 digest")
    output_root = artifacts.get("output_root")
    if output_root is not None and (not isinstance(output_root, str) or Path(output_root).is_absolute()):
        raise ResultError(f"{label}: artifacts.output_root must be a repository-relative path or null")
    trace_analysis = payload["results"].get("trace_analysis")
    if trace_analysis is not None:
        if not isinstance(trace_analysis, dict):
            raise ResultError(f"{label}: results.trace_analysis must be an object or null")
        if trace_analysis.get("status") not in {"completed", "partial"}:
            raise ResultError(f"{label}: results.trace_analysis.status is invalid")
        for key in (
            "finding_count",
            "affected_trace_count",
            "analyzed_trace_count",
            "extracted_candidate_count",
            "model_reviewed_candidate_count",
            "fallback_candidate_count",
            "omitted_candidate_count",
        ):
            value = trace_analysis.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ResultError(f"{label}: results.trace_analysis.{key} must be a non-negative integer")
        digest = artifacts.get("trace_analysis_sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ResultError(f"{label}: artifacts.trace_analysis_sha256 must be a lowercase SHA-256 digest")
    results = payload["results"]
    if not isinstance(results.get("splits"), dict):
        raise ResultError(f"{label}: results.splits must be an object")
    primary = _as_mapping(_as_mapping(results.get("joint")).get("primary_metric"))
    if primary:
        for key in ("id", "label", "unit", "adapter", "source"):
            if not isinstance(primary.get(key), str) or not primary[key]:
                raise ResultError(f"{label}: results.joint.primary_metric.{key} must be a non-empty string")
        value = primary.get("value")
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)):
            raise ResultError(f"{label}: results.joint.primary_metric.value must be numeric or null")

    if "usage" in payload:
        try:
            validate_usage(payload["usage"])
        except ValueError as error:
            raise ResultError(f"{label}: {error}") from error
    optimization = payload.get("optimization")
    if optimization is not None:
        if not isinstance(optimization, dict) or not isinstance(optimization.get("candidates"), list):
            raise ResultError(f"{label}: optimization.candidates must be a list")
        kind = optimization.get("kind")
        if kind is not None and (not isinstance(kind, str) or not kind):
            raise ResultError(f"{label}: optimization.kind must be a non-empty strategy name")
        candidates = optimization["candidates"]
        ids = [c.get("id") for c in candidates if isinstance(c, dict)]
        if (
            len(ids) != len(candidates)
            or not ids
            or any(not isinstance(i, str) or not i for i in ids)
            or len(ids) != len(set(ids))
        ):
            raise ResultError(f"{label}: candidate IDs must be nonempty and unique")
        by_id = {c["id"]: c for c in candidates}
        if optimization.get("baseline") not in by_id or (
            optimization.get("winner") is not None and optimization["winner"] not in by_id
        ):
            raise ResultError(f"{label}: unknown baseline or winner")
        role_evaluations = []
        for role in ("baseline_evaluations", "selected_evaluations"):
            if role in optimization:
                if not isinstance(optimization[role], dict) or set(optimization[role]) - {
                    "train",
                    "validation",
                    "test",
                }:
                    raise ResultError(f"{label}: invalid {role}")
                role_evaluations.extend(optimization[role].values())
        selection = optimization.get("holdout_selection")
        if selection is not None:
            if (
                not isinstance(selection, dict)
                or selection.get("candidate") not in by_id
                or selection.get("basis") != "validation"
                or not isinstance(selection.get("reason"), str)
                or not selection["reason"].strip()
            ):
                raise ResultError(f"{label}: invalid validation-based holdout selection")
        for candidate in candidates:
            parent = candidate.get("parent")
            if parent is not None and parent not in by_id:
                raise ResultError(f"{label}: unknown parent")
            visited = {candidate["id"]}
            while parent is not None:
                if parent in visited:
                    raise ResultError(f"{label}: cyclic candidate lineage")
                visited.add(parent)
                parent = by_id[parent].get("parent")
            if not isinstance(candidate.get("round"), int) or candidate["round"] < 0:
                raise ResultError(f"{label}: candidate generation must be a nonnegative integer")
            description = candidate.get("description", "")
            if not isinstance(description, str) or _redact_diagnostic(description, set()) != description:
                raise ResultError(f"{label}: unsafe candidate description")
            if not isinstance(candidate.get("evaluations"), dict):
                raise ResultError(f"{label}: candidate evaluations must be an object")
            for evaluation in [
                *candidate["evaluations"].values(),
                *candidate.get("smoke", []),
                *(role_evaluations if candidate["id"] == optimization["baseline"] else []),
                *(e for history in candidate.get("evaluation_history", {}).values() for e in history),
            ]:
                if not isinstance(evaluation, dict) or not isinstance(evaluation.get("tasks"), list):
                    raise ResultError(f"{label}: evaluation tasks must be a list")
                score = evaluation.get("score")
                if score is not None and (
                    isinstance(score, bool)
                    or not isinstance(score, int | float)
                    or not math.isfinite(score)
                    or not 0 <= score <= 1
                ):
                    raise ResultError(f"{label}: reward must be a finite ratio or null")
                for task in evaluation["tasks"]:
                    if not isinstance(task, dict) or not isinstance(task.get("id"), str):
                        raise ResultError(f"{label}: invalid task record")
                    value = task.get("reward")
                    if value is not None and (
                        isinstance(value, bool)
                        or not isinstance(value, int | float)
                        or not math.isfinite(value)
                        or not 0 <= value <= 1
                    ):
                        raise ResultError(f"{label}: task reward must be a finite ratio or null")
                    if task.get("outcome") not in {"failed", "partial", "successful", "errored", "missing"}:
                        raise ResultError(f"{label}: invalid task outcome")


def _subbenchmark(config: dict[str, Any], metric: str = "mean_reward") -> dict[str, Any]:
    """Identity excludes model, agent revision, and optimizer revision/settings."""
    profile = _as_mapping(config.get("profile"))
    task_ids = {str(k): sorted(v) for k, v in _as_mapping(config.get("task_ids")).items()}
    protocol = {
        "benchmark": {
            k: v
            for k, v in _as_mapping(config.get("benchmark")).items()
            if k in {"id", "version", "dataset", "datasets"}
        },
        "task_ids": task_ids,
        "metric": metric,
        "agent_timeout_multiplier": profile.get("agent_timeout_multiplier"),
    }
    return {"id": _json_digest({"task_ids": task_ids}), "task_ids": task_ids, "protocol": protocol}


def _subbenchmark_names() -> dict[str, dict[str, str]]:
    path = EXPERIMENTS_DIR / "subbenchmarks.json"
    if not path.is_file():
        return {}
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ResultError(f"{path}: sub-benchmark names must be an object")
    names: dict[str, dict[str, str]] = {}
    for benchmark, entries in payload.items():
        if not isinstance(benchmark, str) or not isinstance(entries, dict):
            raise ResultError(f"{path}: invalid benchmark name mapping")
        names[benchmark] = {}
        for subbenchmark_id, name in entries.items():
            if not isinstance(subbenchmark_id, str) or _SHA256.fullmatch(subbenchmark_id) is None:
                raise ResultError(f"{path}: sub-benchmark IDs must be lowercase SHA-256 digests")
            if not isinstance(name, str) or not name.strip():
                raise ResultError(f"{path}: sub-benchmark names must be non-empty strings")
            names[benchmark][subbenchmark_id] = name.strip()
    return names


def _optimization_metric(config: dict[str, Any]) -> str:
    optimizer = _as_mapping(_as_mapping(config.get("profile")).get("optimizer"))
    objectives = optimizer.get("objective_function")
    if isinstance(objectives, list) and objectives:
        name = _as_mapping(objectives[0]).get("name")
        if isinstance(name, str) and name:
            return name
    return "reward"


def _trial_result_path(trial: dict[str, Any], live: Path | None) -> Path | None:
    """Resolve a local or run-relative result reference within its declared root."""
    uri = _as_mapping(_as_mapping(trial.get("resources")).get("result")).get("uri", "")
    if not isinstance(uri, str):
        raise ResultError(f"Trial {trial.get('id')!r} result URI must be a string")
    if uri.startswith("file://"):
        local = Path(unquote(urlsplit(uri).path))
        if local.is_file():
            return local
        uri = local.as_posix()
    elif not uri.startswith("/"):
        return None
    prefix = "/eval-and-optimize/"
    suffix = uri.partition(prefix)[2]
    if live is not None and suffix:
        path = (live / suffix).resolve()
        if path.is_relative_to(live.resolve()):
            return path
    return None


def _candidate_evaluation(
    reward: dict[str, Any], live: Path | None = None, *, metric: str = "reward"
) -> dict[str, Any]:
    """Serialize a candidate evaluation for baseline and optimizer records."""
    tasks = []
    for trial in reward.get("trials", []):
        value = _as_mapping(_as_mapping(trial.get("metrics")).get(metric)).get("value")
        status = trial.get("status")
        error = bool(trial.get("error")) or status in {"failed", "errored"}
        outcome = (
            "errored"
            if error
            else "missing"
            if value is None
            else "failed"
            if value == 0
            else "successful"
            if value == 1
            else "partial"
        )
        raw: dict[str, Any] = {}
        path = _trial_result_path(trial, live)
        if path is not None and path.is_file():
            raw = _read_json(path)
        start, end = raw.get("started_at"), raw.get("finished_at")
        seconds = (
            (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() if start and end else None
        )
        usage = {**_as_mapping(trial.get("metadata")), **_as_mapping(raw.get("agent_result"))}
        source_hash = _as_mapping(trial.get("metadata")).get("source_result_sha256")
        if raw and path is not None:
            source_hash = _sha256(path)
        tasks.append(
            {
                "id": trial["task_id"],
                "trial_id": trial.get("id"),
                "attempt": trial.get("attempt"),
                "reward": value,
                "status": status,
                "outcome": outcome,
                "seconds": seconds,
                "input_tokens": usage.get("n_input_tokens"),
                "output_tokens": usage.get("n_output_tokens"),
                "usage": None,
                "source_result_sha256": source_hash,
            }
        )
    scored_rewards = [
        task["reward"]
        for task in tasks
        if task["outcome"] not in {"errored", "missing"} and isinstance(task["reward"], int | float)
    ]
    error_count = sum(task["outcome"] == "errored" for task in tasks)
    measured_rewards = (
        [task["reward"] for task in tasks if isinstance(task["reward"], int | float)]
        if metric != "reward"
        else scored_rewards
    )
    retains_error_metrics = metric != "reward" and any(
        task["outcome"] == "errored" and isinstance(task["reward"], int | float) for task in tasks
    )
    score_including_errors = sum(measured_rewards) / len(tasks) if tasks else None
    score_excluding_errors = sum(scored_rewards) / len(scored_rewards) if scored_rewards else None
    score = (
        score_including_errors
        if metric == "reward" and score_including_errors is not None
        else _as_mapping(reward.get("metrics")).get(metric)
    )
    return {
        "score": score,
        "score_including_errors": score_including_errors,
        "score_excluding_errors": score_excluding_errors,
        "error_count": error_count,
        "total_trials": len(tasks),
        "expected_trials": None,
        "observed_trials": len(tasks),
        "tasks": tasks,
        "metric": metric,
        "aggregation": (
            "mean over all recorded trials; measured error metrics retained"
            if retains_error_metrics
            else "mean over all recorded trials; errored trials count as zero"
        )
        if score is not None
        and score_including_errors is not None
        and math.isclose(score, score_including_errors, rel_tol=1e-12, abs_tol=1e-12)
        else "recorded aggregate",
        "source": "candidate rewards",
        "tokens": None,
        "seconds": None,
        "budget_checkpoint": _as_mapping(reward.get("metadata")).get("budget_checkpoint"),
    }


def _summary_evaluation(summary: dict[str, Any], *, metric: str = "reward") -> dict[str, Any]:
    """Serialize a runner summary through the shared evaluation contract."""
    payload = summary.get("evaluation")
    if not isinstance(payload, dict):
        raise ResultError("Evaluation payload is required; record artifacts produced by the current runner")
    evaluation = _candidate_evaluation(payload, metric=metric)
    for field, actual in (
        ("observed_trials", evaluation["observed_trials"]),
        ("harness_error_count", evaluation["error_count"]),
    ):
        if summary.get(field) is not None and summary[field] != actual:
            raise ResultError(f"Evaluation payload does not match summary {field}")
    score = _as_mapping(summary.get("aggregate_metrics")).get(metric)
    if metric == "reward" and score is None:
        score = _default_primary_metric(summary)["value"]
    primary = _as_mapping(summary.get("primary_metric"))
    if metric == "reward" and primary:
        score = primary.get("value")
    levels_ratio = metric == "reward" and primary.get("id") == "levels_solved_ratio"
    aggregation = "recorded aggregate"
    if levels_ratio:
        aggregation = "total solved levels / total available levels"
    elif primary.get("id") == "mean_reward_over_expected":
        aggregation = "mean over expected trials"
    elif (
        score is not None
        and evaluation["score_including_errors"] is not None
        and math.isclose(score, evaluation["score_including_errors"], rel_tol=1e-12, abs_tol=1e-12)
    ):
        aggregation = (
            evaluation["aggregation"]
            if evaluation["aggregation"] == "mean over all recorded trials; measured error metrics retained"
            else "mean over expected trials"
            if summary.get("expected_trials") == evaluation["observed_trials"]
            else evaluation["aggregation"]
        )
    return {
        **evaluation,
        "score": score,
        "score_including_errors": score if levels_ratio else evaluation["score_including_errors"],
        "score_excluding_errors": None if levels_ratio else evaluation["score_excluding_errors"],
        "metric": primary["label"] if levels_ratio else metric,
        "aggregation": aggregation,
        "source": "runner summary",
        "expected_trials": summary.get("expected_trials"),
        "tokens": summary.get("tokens"),
        "seconds": summary.get("elapsed_seconds"),
    }


def _record_optimization(
    root: Path,
    family: Path,
    config: dict[str, Any],
    iteration: Path,
    *,
    results_dir: Path,
    capture_mode: str,
    include_incomplete: bool,
    saved_evaluations: dict[tuple[str, str], tuple[dict[str, Any], str]],
) -> Path:
    # Prefer final exported state. Never count live/download copies as extra runs.
    final = iteration / "experiment/eval-and-optimize"
    live = final if (final / "run.json").is_file() else iteration / "experiment/openshell-live/eval-and-optimize"
    # Dashboard validation/build stays usable with only the Python standard library.
    from pydantic import ValidationError

    from benchmarks.runner import _complete_iteration
    from experimenter.entities import Candidate, ExperimentRun, Task
    from experimenter.experimenter.components.evaluator.harbor import trials_from_job_dir

    run = _read_json(live / "run.json")
    try:
        ExperimentRun.model_validate(run)
    except ValidationError:
        raise ResultError(f"{live / 'run.json'}: invalid current run record") from None
    complete = run["status"] == "completed"
    if not complete and not include_incomplete:
        raise ResultError(
            f"{iteration.name}: run is {run.get('status')!r}; use --include-incomplete to deliberately record a snapshot"
        )
    candidate_paths = sorted((live / "candidates").glob("*.json"))
    raw_candidates = [_read_json(path) for path in candidate_paths]
    if not raw_candidates:
        raise ResultError(f"{live}: no candidate records")
    labels: set[str] = set()
    for path, raw in zip(candidate_paths, raw_candidates, strict=True):
        try:
            candidate = Candidate.model_validate(raw)
        except ValidationError:
            raise ResultError(f"{path}: invalid current candidate record") from None
        if candidate.run_id != run["id"]:
            raise ResultError(f"{path}: candidate belongs to a different run")
        if path.stem != candidate.label:
            raise ResultError(f"{path}: filename does not match candidate label")
        labels.add(candidate.label)
    parents = {c["label"]: c.get("ancestor") for c in raw_candidates}
    for label in labels:
        seen: set[str] = set()
        parent = label
        while parent is not None:
            if parent not in parents:
                raise ResultError("Unknown candidate parent")
            if parent in seen:
                raise ResultError("Candidate ancestry is cyclic")
            seen.add(parent)
            parent = parents[parent]
    secrets = _secret_values(config)
    metric = _optimization_metric(config)
    candidates: list[dict[str, Any]] = []
    for c in sorted(raw_candidates, key=lambda c: (c["generation"], c["label"])):
        ancestor = c.get("ancestor")
        if ancestor and ancestor not in labels:
            raise ResultError(f"Unknown candidate parent {ancestor!r}")
        evaluations = {
            split: _candidate_evaluation(reward, live, metric=metric)
            for split, reward in c.get("rewards", {}).items()
            if split in {"train", "validation", "test"}
        }
        smoke = []
        # Non-full training scopes are kept separately, without asserting a gate
        # decision or combining them with full train rewards. Scope size can vary.
        for folder in sorted((live / "results").glob(c["label"] + "-train-subset-*")):
            metadata_path = folder / "metadata.json"
            if not metadata_path.is_file():
                continue
            metadata = _read_json(metadata_path)
            scope = [t["task_id"] for t in _as_mapping(metadata.get("envelope")).get("tasks", [])]
            recorded_train_scope = {t["id"] for t in _as_mapping(evaluations.get("train")).get("tasks", [])}
            if (
                not scope
                or set(scope) == set(_as_mapping(config.get("task_ids")).get("train", []))
                or set(scope) == recorded_train_scope
            ):
                continue
            trials = []
            tasks = [Task(id=task_id) for task_id in scope]
            for job in sorted(folder.glob("artifacts/results/*")):
                if job.is_dir():
                    trials.extend(
                        trial.model_dump(mode="json")
                        for trial in trials_from_job_dir(job, tasks)
                        if trial.task_id in scope
                    )
            smoke.append({"task_ids": scope, **_candidate_evaluation({"trials": trials}, live, metric=metric)})
        candidates.append(
            {
                "id": c["label"],
                "parent": ancestor,
                "round": c["generation"],
                "killed_generation": c.get("killed_generation"),
                "description": _redact_diagnostic(c.get("description") or "", secrets),
                "evaluations": evaluations,
                "smoke": smoke,
            }
        )
    winner = run.get("winner_agent")
    if winner is not None and winner not in labels:
        raise ResultError(f"Unknown winner {winner!r}")
    iteration_summary_path = iteration / "summary.json"
    summary = _read_json(iteration_summary_path) if iteration_summary_path.is_file() else {}
    baseline_path = family / "baseline/summary.json"
    baseline_summary = _as_mapping(summary.get("shared_baseline"))
    if not baseline_summary and baseline_path.is_file():
        baseline_summary = _read_json(baseline_path)
    baseline = next((c for c in candidates if c["round"] == 0 and c["parent"] is None), None)
    if baseline is None:
        raise ResultError("Optimization history has no baseline candidate")
    baseline_evaluations = dict(baseline["evaluations"])
    for split, split_summary in _as_mapping(baseline_summary.get("splits")).items():
        if (
            split in {"train", "validation", "test"}
            and isinstance(split_summary, dict)
            and (split == "test" or split not in baseline_evaluations)
        ):
            baseline_evaluations[split] = _summary_evaluation(split_summary, metric=metric)
        if (
            split in {"train", "validation", "test"}
            and split not in baseline["evaluations"]
            and isinstance(split_summary, dict)
        ):
            baseline["evaluations"][split] = baseline_evaluations[split]
    winner_summary = _as_mapping(summary.get("winner"))
    winner_path = iteration / "winner/summary.json"
    if not winner_summary and winner_path.is_file():
        winner_summary = _read_json(winner_path)
    by_id = {candidate["id"]: candidate for candidate in candidates}
    selected_evaluations = dict(by_id[winner]["evaluations"]) if winner else {}
    if winner == baseline["id"]:
        selected_evaluations.pop("test", None)
    if winner and winner_summary:
        selected_evaluations["test"] = _summary_evaluation(winner_summary, metric=metric)
        # Selection can retain the seed. Its final test is a separate measurement,
        # never a replacement for the original baseline test.
        if winner != baseline["id"]:
            previous = by_id[winner]["evaluations"].get("test")
            if previous:
                by_id[winner].setdefault("evaluation_history", {}).setdefault("test", []).append(previous)
            by_id[winner]["evaluations"]["test"] = selected_evaluations["test"]
    for (agent, split), (saved_summary, _) in saved_evaluations.items():
        candidate_id = baseline["id"] if agent == "agent-0" else agent
        if candidate_id not in by_id:
            raise ResultError(f"Saved split evaluation refers to unknown candidate {agent!r}")
        evaluation = _summary_evaluation(saved_summary, metric=metric)
        evaluation["source"] = "standalone split evaluation"
        previous = by_id[candidate_id]["evaluations"].get(split)
        if previous:
            by_id[candidate_id].setdefault("evaluation_history", {}).setdefault(split, []).append(previous)
        by_id[candidate_id]["evaluations"][split] = evaluation
        if candidate_id == baseline["id"]:
            baseline_evaluations[split] = evaluation
        elif candidate_id == winner:
            selected_evaluations[split] = evaluation
    resolved_path = iteration / "resolved-run.yaml"
    resolved = _read_yaml(resolved_path) if resolved_path.is_file() else {}
    if summary and (
        summary.get("fingerprint") != config.get("fingerprint")
        or summary.get("iteration") != resolved.get("iteration")
        or _as_mapping(summary.get("optimizer")).get("winner_label") != winner
    ):
        raise ResultError(f"{iteration_summary_path}: iteration identity or winner does not match the optimizer")
    expected_trials = len(_as_mapping(config.get("task_ids")).get("test", [])) * _as_mapping(config.get("profile")).get(
        "evaluation_attempts", 1
    )
    complete = (
        complete
        and bool(winner)
        and _complete_iteration(
            iteration_summary_path,
            fingerprint=config.get("fingerprint"),
            iteration=resolved.get("iteration"),
            expected_trials=expected_trials,
        )
    )
    if not complete and not include_incomplete:
        raise ResultError(
            f"{iteration.name}: held-out comparison is incomplete; use --include-incomplete for a snapshot"
        )
    # Content identity includes all exported evidence; raw file mtimes never
    # turn a copied run into a new submission.
    optimizer = _as_mapping(_as_mapping(config.get("profile")).get("optimizer"))
    strategy_config = _as_mapping(optimizer.get("strategy_config"))
    if isinstance(run.get("strategy"), str) and run["strategy"]:
        optimization_kind = run["strategy"]
    elif isinstance(config.get("coding_agent"), dict):
        optimization_kind = "coding-agent-control"
    elif optimizer.get("strategy") == "autosaddler":
        optimization_kind = "autosaddler"
    else:
        optimization_kind = "experimenter"
    optimization = {
        "kind": optimization_kind,
        "run_id": run.get("id"),
        "name": _redact_diagnostic(run.get("name") or "", secrets),
        "iteration": iteration.name,
        "recorded_status": run.get("status"),
        "sources_sha256": {
            str(p.relative_to(family)): _sha256(p)
            for p in [
                live / "run.json",
                family / "resolved-config.yaml",
                *candidate_paths,
                *([iteration_summary_path] if iteration_summary_path.is_file() else []),
            ]
        },
        "split_evaluations_sha256": {
            f"{agent}/{split}": digest for (agent, split), (_, digest) in saved_evaluations.items()
        },
        "winner": winner,
        "baseline": baseline["id"],
        "baseline_evaluations": baseline_evaluations,
        "selected_evaluations": selected_evaluations,
        "candidates": candidates,
        "models": {
            "smart": strategy_config.get("sdk_model")
            if optimization_kind == "autosaddler"
            else _as_mapping(config.get("optimizer_models")).get("default")
            or _as_mapping(config.get("coding_agent")).get("model")
            or _as_mapping(_as_mapping(config.get("codex")).get("codex")).get("model"),
            "fast": _as_mapping(config.get("optimizer_models")).get("fast"),
            **{
                role: connection
                for role, connection in _as_mapping(config.get("optimizer_models")).items()
                if role not in {"default", "fast"}
            },
            "verifier": _as_mapping(config.get("environment")).get("JUDGE_MODEL"),
        },
    }
    safe_config = _redact_publication_config(config)
    config_digest = _json_digest(safe_config)
    summary_digest = _json_digest(optimization)
    digest = _json_digest({"config": config_digest, "optimization": summary_digest})
    existing = _find_existing(results_dir, digest)
    if (
        existing
        and _as_mapping(_read_json(existing).get("artifacts")).get("generator_version") == RESULT_GENERATOR_VERSION
    ):
        return existing
    recorded_at = _utc_iso()
    identity_time = _parse_time(resolved.get("started_at"), name="iteration started_at") or recorded_at
    stamp = datetime.fromisoformat(identity_time).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{digest[:8]}"
    benchmark = str(_as_mapping(config.get("benchmark")).get("id") or "unknown")
    profile = str(config.get("profile_name") or "optimization")
    result = {
        "schema_version": 1,
        "run": {
            "id": run_id,
            "status": "completed" if complete else "partial",
            "capture_mode": capture_mode,
            "profile": profile,
            "benchmark": benchmark,
            "baseline": str(_as_mapping(config.get("baseline")).get("id") or "unknown"),
            "model": _as_mapping(config.get("environment")).get("AUT_MODEL_NAME"),
            "comparison_key": _subbenchmark(config)["id"],
            "recorded_at": recorded_at,
            "started_at": resolved.get("started_at"),
            "finished_at": None,
        },
        "source": {
            "experimenter_commit": _as_mapping(
                resolved.get("experimenter_checkout") or config.get("experimenter_checkout")
            ).get("commit"),
            "registry_commit": _as_mapping(config.get("registry")).get("resolved_commit"),
            "baseline_commit": _as_mapping(_as_mapping(config.get("baseline")).get("source")).get("commit"),
        },
        "experiment": {"resolved_config": safe_config},
        "subbenchmark": _subbenchmark(config),
        "optimization": optimization,
        "results": {"joint": {}, "splits": {}, "failures": []},
        "artifacts": {
            "generator_version": RESULT_GENERATOR_VERSION,
            "record_digest": digest,
            "summary_sha256": summary_digest,
            "resolved_config_sha256": _sha256(family / "resolved-config.yaml"),
            "summary_digest_kind": "canonical exported optimization JSON",
            "output_root": _repo_relative(root),
            "output_name": root.name,
        },
    }
    validate_result(result)
    destination = existing or _result_path(results_dir, benchmark, profile, run_id)
    attach_usage(result, collect_usage(family, iteration, result))
    validate_result(result)
    _write_json(destination, result)
    return destination


def record_artifact_root(
    artifact_root: Path,
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    capture_mode: str = "live",
    launcher: str | None = None,
    config_path: Path | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    exit_code: int | None = None,
    include_incomplete: bool = False,
    include_trace_analysis: bool = True,
) -> list[Path]:
    """Create durable result records from one benchmark output root."""
    artifact_root = artifact_root.expanduser().resolve()
    index_path = artifact_root / "index.json"
    index = _read_json(index_path)
    pairings = index.get("pairings")
    if not isinstance(pairings, list) or not pairings:
        raise ResultError(f"{index_path} has no benchmark pairings")
    saved_evaluations: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    for path in sorted((artifact_root / "evaluations").glob("*/*/summary.json")):
        agent, split = path.parent.parent.name, path.parent.name
        summary = _read_json(path)
        if (
            summary.get("schema_version") != 1
            or summary.get("agent") != agent
            or summary.get("split") != split
            or split not in {"train", "validation", "test"}
        ):
            raise ResultError(f"{path}: saved split evaluation does not match its directory")
        saved_evaluations[(agent, split)] = (summary, _sha256(path))
    if saved_evaluations and len(pairings) != 1:
        raise ResultError("Saved split evaluations require exactly one benchmark pairing")
    started_at = _parse_time(started_at, name="started_at")
    finished_at = _parse_time(finished_at, name="finished_at")
    paths: list[Path] = []
    trace_analysis_payload, trace_analysis_digest = (
        _trace_analysis(artifact_root) if include_trace_analysis else (None, None)
    )
    compact_trace_analysis = _compact_trace_analysis(trace_analysis_payload)

    for pairing_value in pairings:
        if not isinstance(pairing_value, dict):
            raise ResultError(f"{index_path} contains a non-object pairing")
        pairing = pairing_value
        family = (
            artifact_root
            / _reference_id(pairing.get("benchmark"))
            / str(pairing.get("profile") or "")
            / _reference_id(pairing.get("baseline"))
        )
        iterations = sorted((family / "iterations").glob("iteration-*"))
        if iterations:
            config = _read_yaml(family / "resolved-config.yaml")
            for iteration in iterations:
                destination = _record_optimization(
                    artifact_root,
                    family,
                    config,
                    iteration,
                    results_dir=results_dir,
                    capture_mode=capture_mode,
                    include_incomplete=include_incomplete,
                    saved_evaluations=saved_evaluations,
                )
                result = _read_json(destination)
                if finished_at is not None:
                    result["run"]["finished_at"] = finished_at
                if exit_code is not None:
                    result["run"]["benchmark_exit_code"] = exit_code
                if launcher is not None:
                    result["run"]["launcher"] = launcher
                if config_path is not None:
                    result["source"]["config_path"] = _repo_relative(config_path)
                validate_result(result)
                if result != _read_json(destination):
                    _write_json(destination, result)
                if trace_analysis_payload is not None:
                    result = _read_json(destination)
                    result["results"]["trace_analysis"] = compact_trace_analysis
                    result["artifacts"]["trace_analysis_sha256"] = trace_analysis_digest
                    validate_result(result)
                    _write_json(destination, result)
                    _write_trace_analysis(destination.with_name("trace_analysis.json"), trace_analysis_payload)
                paths.append(destination)
            continue
        summary_path, resolved_config_path = _resolve_pairing_paths(artifact_root, pairing)
        if not resolved_config_path.is_file():
            raise ResultError(f"Resolved config is missing: {resolved_config_path}")
        summary = _read_json(summary_path)
        if saved_evaluations:
            splits = summary.get("splits")
            if not isinstance(splits, dict):
                splits = {}
                summary["splits"] = splits
            for (agent, split), (saved_summary, _) in saved_evaluations.items():
                if agent != "agent-0":
                    raise ResultError(f"Saved split evaluation refers to unknown candidate {agent!r}")
                splits[split] = saved_summary
        config = _read_yaml(resolved_config_path)
        shared_joint = _shared_baseline_joint(summary_path, summary, config)
        if shared_joint is not None:
            summary = {**summary, "joint": shared_joint[0]}
        safe_config = _redact_publication_config(config)
        summary_digest = _sha256(summary_path)
        config_digest = _sha256(resolved_config_path)
        artifact_mtime = _utc_iso(datetime.fromtimestamp(summary_path.stat().st_mtime, tz=UTC))
        identity_time = finished_at or artifact_mtime
        record_digest = _json_digest(
            {
                "summary_sha256": summary_digest,
                "split_evaluations_sha256": {
                    f"{agent}/{split}": digest for (agent, split), (_, digest) in saved_evaluations.items()
                },
                "resolved_config_sha256": config_digest,
                "finished_at": identity_time,
                "benchmark": pairing.get("benchmark"),
                "baseline": pairing.get("baseline"),
                "profile": pairing.get("profile"),
                **({"joint_inputs_sha256": shared_joint[1]} if shared_joint is not None else {}),
            }
        )
        benchmark = str(pairing.get("benchmark") or "unknown")
        primary_metrics = _primary_metrics(benchmark, summary_path, summary, task_splits=_task_splits(config))
        if shared_joint is not None:
            primary_metrics["joint"]["inputs_digest"] = shared_joint[1]
        for (_, split), (saved_summary, _) in saved_evaluations.items():
            primary_metrics[split] = _default_primary_metric(saved_summary)
            primary_metrics[split]["source"] = "standalone split evaluation"
        profile_name = str(config.get("profile_name") or pairing.get("profile") or "unknown-profile")
        compact_time = identity_time.replace("-", "").replace(":", "").replace("+00:00", "Z")
        compact_time = compact_time.split(".", maxsplit=1)[0].removesuffix("Z") + "Z"
        run_id = f"{compact_time}-{record_digest[:8]}"
        destination = _result_path(results_dir, benchmark, profile_name, run_id)
        existing = _find_existing(results_dir, record_digest)
        existing_artifacts: dict[str, Any] = {}
        if existing is not None:
            if existing != destination:
                if destination.exists():
                    raise ResultError(f"Cannot move {existing} to occupied result path {destination}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                existing.replace(destination)
                existing = destination
            existing_payload = _read_json(existing)
            existing_artifacts = _as_mapping(existing_payload.get("artifacts"))
            existing_primary = _as_mapping(
                _as_mapping(_as_mapping(existing_payload.get("results")).get("joint")).get("primary_metric")
            )
            if (
                existing_artifacts.get("generator_version") == RESULT_GENERATOR_VERSION
                and existing_primary.get("inputs_digest") == primary_metrics["joint"].get("inputs_digest")
                and existing_artifacts.get("trace_analysis_sha256") == trace_analysis_digest
                and (trace_analysis_payload is None or existing.with_name("trace_analysis.json").is_file())
                and all(
                    not isinstance(_as_mapping(value).get("evaluation"), dict)
                    or (
                        "score" in _as_mapping(existing_payload["results"]["splits"].get(split))
                        and existing_payload["results"]["splits"][split].get("tasks")
                        == _candidate_evaluation(value["evaluation"])["tasks"]
                    )
                    for split, value in _as_mapping(summary.get("splits")).items()
                )
            ):
                paths.append(existing)
                continue

        baseline = str(pairing.get("baseline") or "unknown")
        run_status, quality_status = _status(pairing, summary, exit_code)
        splits = _as_mapping(summary.get("splits"))
        joint_metrics = _synthesized_joint_metrics(summary)
        joint_metrics["primary_metric"] = primary_metrics["joint"]
        split_metrics: dict[str, dict[str, Any]] = {}
        for name, value in splits.items():
            compact = _compact_metrics(value)
            compact["primary_metric"] = primary_metrics.get(str(name), _default_primary_metric(value))
            compact.update(_summary_evaluation({**value, "primary_metric": compact["primary_metric"]}))
            if ("agent-0", str(name)) in saved_evaluations:
                compact["source"] = "standalone split evaluation"
            split_metrics[str(name)] = compact
        explicit_config = _repo_relative(config_path) if config_path is not None else None
        resolved_config_relative = _repo_relative(resolved_config_path) or existing_artifacts.get("resolved_config")
        model = None
        environment = config.get("environment")
        if isinstance(environment, dict) and isinstance(environment.get("AUT_MODEL_NAME"), str):
            model = environment["AUT_MODEL_NAME"]

        result = {
            "schema_version": 1,
            "run": {
                "id": run_id,
                "status": run_status,
                "quality_status": quality_status,
                "capture_mode": capture_mode,
                "launcher": launcher,
                "profile": profile_name,
                "benchmark": benchmark,
                "baseline": baseline,
                "model": model,
                "started_at": started_at,
                "finished_at": finished_at,
                "artifact_modified_at": artifact_mtime,
                "recorded_at": _utc_iso(),
                "benchmark_exit_code": exit_code,
                "config_fingerprint": config.get("fingerprint"),
                "comparison_key": _comparison_key(safe_config),
            },
            "source": {
                "experimenter_commit": (
                    config.get("experimenter_checkout", {}).get("commit")
                    if isinstance(config.get("experimenter_checkout"), dict)
                    else None
                ),
                "registry_repository": (
                    config.get("registry", {}).get("repository") if isinstance(config.get("registry"), dict) else None
                ),
                "registry_commit": (
                    config.get("registry", {}).get("resolved_commit")
                    if isinstance(config.get("registry"), dict)
                    else None
                ),
                "baseline_commit": (
                    config.get("baseline", {}).get("source", {}).get("commit")
                    if isinstance(config.get("baseline"), dict)
                    and isinstance(config.get("baseline", {}).get("source"), dict)
                    else None
                ),
                "config_path": explicit_config,
            },
            "experiment": {"resolved_config": safe_config},
            "results": {
                "joint": joint_metrics,
                "splits": split_metrics,
                "failures": _failure_summary(summary, secret_values=_secret_values(config)),
                "trace_analysis": compact_trace_analysis,
            },
            "artifacts": {
                "generator_version": RESULT_GENERATOR_VERSION,
                "output_root": _repo_relative(artifact_root) or existing_artifacts.get("output_root"),
                "output_name": artifact_root.name,
                "resolved_config": resolved_config_relative,
                "record_digest": record_digest,
                "summary_sha256": summary_digest,
                "resolved_config_sha256": config_digest,
                "trace_analysis_sha256": trace_analysis_digest,
            },
            "ci": _safe_ci_metadata(),
        }
        validate_result(result)
        if trace_analysis_payload is not None:
            _write_trace_analysis(destination.with_name("trace_analysis.json"), trace_analysis_payload)
        _write_json(destination, result)
        paths.append(destination)
    return paths


def backfill_artifacts(artifacts_root: Path, *, results_dir: Path = DEFAULT_RESULTS_DIR) -> list[Path]:
    """Discover current-format benchmark output roots and record them idempotently."""
    artifacts_root = artifacts_root.expanduser().resolve()
    indexes = [artifacts_root / "index.json"] if (artifacts_root / "index.json").is_file() else []
    indexes.extend(path for path in artifacts_root.rglob("index.json") if path not in indexes)
    if not indexes:
        raise ResultError(f"No index.json files found under {artifacts_root}")
    recorded: list[Path] = []
    for index_path in sorted(indexes):
        recorded.extend(record_artifact_root(index_path.parent, results_dir=results_dir, capture_mode="backfill"))
    return recorded


def load_results(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[dict[str, Any]]:
    """Load and validate every durable result."""
    if not results_dir.exists():
        return []
    loaded: list[dict[str, Any]] = []
    run_ids: set[str] = set()
    record_digests: set[str] = set()
    optimization_runs: set[tuple[str, str]] = set()
    subbenchmark_names = _subbenchmark_names()
    for path in sorted(results_dir.rglob("result.json")):
        if path.stat().st_size > MAX_RESULT_BYTES:
            raise ResultError(f"{path} exceeds the {MAX_RESULT_BYTES}-byte durable-result limit")
        payload = _read_json(path)
        validate_result(payload, path=path)
        run_id = payload["run"]["id"]
        expected_path = _result_path(results_dir, payload["run"]["benchmark"], payload["run"]["profile"], run_id)
        if path != expected_path:
            raise ResultError(f"{path} must use the canonical durable-result path {expected_path}")
        digest = payload["artifacts"]["record_digest"]
        if run_id in run_ids:
            raise ResultError(f"Duplicate run id {run_id!r} at {path}")
        if digest in record_digests:
            raise ResultError(f"Duplicate record digest {digest!r} at {path}")
        run_ids.add(run_id)
        record_digests.add(digest)
        optimization = _as_mapping(payload.get("optimization"))
        optimization_identity = (optimization.get("run_id"), optimization.get("iteration"))
        if all(isinstance(value, str) and value for value in optimization_identity):
            typed_identity = cast(tuple[str, str], optimization_identity)
            if typed_identity in optimization_runs:
                raise ResultError(
                    f"Duplicate optimization run {typed_identity[0]!r} iteration {typed_identity[1]!r} at {path}"
                )
            optimization_runs.add(typed_identity)
        metric_id = _as_mapping(_as_mapping(payload["results"].get("joint")).get("primary_metric")).get(
            "id", "mean_reward"
        )
        if metric_id == "mean_reward_over_expected":
            metric_id = "mean_reward"
        recorded_subbenchmark = _as_mapping(payload.get("subbenchmark"))
        derived_subbenchmark = _subbenchmark(payload["experiment"]["resolved_config"], str(metric_id))
        task_ids = {
            str(split): sorted(tasks) for split, tasks in _as_mapping(recorded_subbenchmark.get("task_ids")).items()
        } or derived_subbenchmark["task_ids"]
        subbenchmark_id = _json_digest({"task_ids": task_ids})
        aliases = {
            alias
            for alias in [
                recorded_subbenchmark.get("id"),
                _json_digest(derived_subbenchmark["protocol"]),
                *(recorded_subbenchmark["aliases"] if isinstance(recorded_subbenchmark.get("aliases"), list) else []),
            ]
            if isinstance(alias, str) and alias != subbenchmark_id
        }
        benchmark_family = payload["run"]["benchmark"].partition("@")[0]
        payload["subbenchmark"] = {
            **derived_subbenchmark,
            **recorded_subbenchmark,
            "id": subbenchmark_id,
            "task_ids": task_ids,
            "aliases": sorted(aliases),
        }
        name = _as_mapping(subbenchmark_names.get(benchmark_family)).get(subbenchmark_id)
        if name is not None:
            payload["subbenchmark"]["name"] = name
        loaded.append(payload)
    return loaded


def _repository_context(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Link repository files at the build revision, never the optimizer pin."""
    candidates: set[str] = set()
    record_paths = {}
    for result in results:
        config_path = _as_mapping(result.get("source")).get("config_path")
        if isinstance(config_path, str) and not Path(config_path).is_absolute() and ".." not in Path(config_path).parts:
            candidates.add(config_path)
        run = _as_mapping(result.get("run"))
        if all(run.get(k) for k in ("id", "benchmark", "profile")):
            path = _result_path(DEFAULT_RESULTS_DIR, run["benchmark"], run["profile"], run["id"])
            relative = _repo_relative(path)
            if relative:
                candidates.add(relative)
                record_paths[run["id"]] = relative
    revision = os.environ.get("CI_COMMIT_SHA", "")
    in_ci = bool(os.environ.get("CI")) and bool(re.fullmatch(r"[0-9a-f]{40}", revision))
    available: set[str] = set()
    if in_ci:
        # The Pages image has Python only; the CI checkout is already at this SHA.
        available = {p for p in candidates if (REPO_ROOT / p).is_file()}
    else:
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if candidates:
                available = set(
                    subprocess.check_output(
                        [
                            "git",
                            "-C",
                            str(REPO_ROOT),
                            "ls-tree",
                            "-r",
                            "--name-only",
                            revision,
                            "--",
                            *sorted(candidates),
                        ],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    ).splitlines()
                )
        except (OSError, subprocess.CalledProcessError):
            revision = ""
    return {
        "revision": revision,
        "repository": _repository_url(),
        "paths": sorted(available),
        "records": {key: value for key, value in record_paths.items() if value in available},
    }


def _publish_trace_analysis_reports(results: list[dict[str, Any]], results_dir: Path, output_dir: Path) -> None:
    """Copy validated full reports and add their relative URLs to dashboard data."""
    for result in results:
        compact = _as_mapping(_as_mapping(result.get("results")).get("trace_analysis"))
        if not compact:
            continue
        run = _as_mapping(result.get("run"))
        run_id = str(run["id"])
        result_path = _result_path(results_dir, run["benchmark"], run["profile"], run_id)
        payload, digest = _trace_analysis(result_path.parent)
        if payload is None or digest is None:
            raise ResultError(f"Detailed trace analysis is missing for run {run_id}")
        expected_digest = _as_mapping(result.get("artifacts")).get("trace_analysis_sha256")
        if digest != expected_digest:
            raise ResultError(f"Detailed trace analysis digest does not match result for run {run_id}")
        relative = Path("reports") / run_id / "trace_analysis.json"
        _write_trace_analysis(output_dir / relative, payload)
        compact["report_path"] = relative.as_posix()


def _official_results(path: Path) -> dict[str, Any]:
    """Load reviewed external context without fetching mutable leaderboards at build time."""
    payload = _read_json(path)
    if payload.get("schema_version") != 1 or not isinstance(payload.get("references"), list):
        raise ResultError(f"{path}: expected schema_version 1 and a references array")
    benchmarks: set[str] = set()
    required = ("benchmark", "benchmark_label", "version", "metric", "scope", "snapshot", "source_label")
    for index, reference in enumerate(payload["references"]):
        if not isinstance(reference, dict):
            raise ResultError(f"{path}: references[{index}] must be an object")
        for field in required:
            if not isinstance(reference.get(field), str) or not reference[field]:
                raise ResultError(f"{path}: references[{index}].{field} must be a non-empty string")
        benchmark = cast(str, reference["benchmark"])
        if benchmark in benchmarks:
            raise ResultError(f"{path}: duplicate official reference for {benchmark}")
        benchmarks.add(benchmark)
        score = reference.get("score")
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, int | float)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ResultError(f"{path}: references[{index}].score must be a ratio from 0 to 1 or null")
        if score is None and (not isinstance(reference.get("note"), str) or not reference["note"]):
            raise ResultError(f"{path}: references[{index}].note is required when score is null")
        if score is not None and (not isinstance(reference.get("leader"), str) or not reference["leader"]):
            raise ResultError(f"{path}: references[{index}].leader is required when score is recorded")
        source_url = reference.get("source_url")
        if not isinstance(source_url, str) or not source_url.startswith("https://"):
            raise ResultError(f"{path}: references[{index}].source_url must be an HTTPS URL")
    return payload


def _overview_config(results_dir: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Load explicit run and sub-benchmark promotion decisions for the overview."""
    path = results_dir / "overview.json"
    if not path.is_file():
        return {"runs": [], "subbenchmarks": []}
    payload = _read_json(path)
    if not {"runs", "subbenchmarks"}.issubset(payload) or not set(payload).issubset(
        {"runs", "subbenchmarks", "comparisons", "excluded_splits", "measurement_groups", "publication_normalization"}
    ):
        raise ResultError(
            f"{path}: overview config must contain runs, subbenchmarks, and optional comparisons, "
            "excluded_splits, or measurement_groups"
        )
    if not isinstance(payload["runs"], list) or not isinstance(payload["subbenchmarks"], list):
        raise ResultError(f"{path}: runs and subbenchmarks must be lists")
    if not isinstance(payload.get("comparisons", []), list):
        raise ResultError(f"{path}: comparisons must be a list")
    if not isinstance(payload.get("excluded_splits", []), list):
        raise ResultError(f"{path}: excluded_splits must be a list")

    known_runs = {result["run"]["id"] for result in results}
    known_benchmarks = {result["run"]["benchmark"].partition("@")[0] for result in results}
    known_subbenchmarks = {
        (result["run"]["benchmark"].partition("@")[0], result["subbenchmark"]["id"]) for result in results
    }
    seen_runs: set[str] = set()
    for entry in payload["runs"]:
        if not isinstance(entry, dict) or set(entry) != {"id", "promoted"}:
            raise ResultError(f"{path}: each run must contain only id and promoted")
        run_id = entry["id"]
        if not isinstance(run_id, str) or not run_id or not isinstance(entry["promoted"], bool):
            raise ResultError(f"{path}: run IDs must be non-empty strings and promoted must be boolean")
        if run_id in seen_runs:
            raise ResultError(f"{path}: duplicate run {run_id}")
        if run_id not in known_runs:
            raise ResultError(f"{path}: unknown run {run_id}")
        seen_runs.add(run_id)

    seen_subbenchmarks: set[tuple[str, str]] = set()
    for entry in payload["subbenchmarks"]:
        if not isinstance(entry, dict) or set(entry) != {"benchmark", "id", "promoted"}:
            raise ResultError(f"{path}: each subbenchmark must contain only benchmark, id, and promoted")
        benchmark, subbenchmark_id = entry["benchmark"], entry["id"]
        if (
            not isinstance(benchmark, str)
            or not benchmark
            or not isinstance(subbenchmark_id, str)
            or not subbenchmark_id
            or not isinstance(entry["promoted"], bool)
        ):
            raise ResultError(f"{path}: subbenchmark identities must be non-empty strings and promoted must be boolean")
        identity = (benchmark, subbenchmark_id)
        if identity in seen_subbenchmarks:
            raise ResultError(f"{path}: duplicate subbenchmark {benchmark}/{subbenchmark_id}")
        if identity not in known_subbenchmarks:
            raise ResultError(f"{path}: unknown subbenchmark {benchmark}/{subbenchmark_id}")
        seen_subbenchmarks.add(identity)

    seen_excluded_splits: set[tuple[str, str]] = set()
    for entry in payload.get("excluded_splits", []):
        if not isinstance(entry, dict) or set(entry) != {"benchmark", "split", "reason"}:
            raise ResultError(f"{path}: each excluded split must contain only benchmark, split, and reason")
        benchmark, split, reason = entry["benchmark"], entry["split"], entry["reason"]
        if (
            not isinstance(benchmark, str)
            or benchmark not in known_benchmarks
            or not isinstance(split, str)
            or not split
            or not isinstance(reason, str)
            or not reason
        ):
            raise ResultError(f"{path}: excluded split benchmark, split, and reason must be valid non-empty strings")
        identity = (benchmark, split)
        if identity in seen_excluded_splits:
            raise ResultError(f"{path}: duplicate excluded split {benchmark}/{split}")
        seen_excluded_splits.add(identity)

    promoted_runs = {entry["id"] for entry in payload["runs"] if entry["promoted"]}
    seen_comparisons: set[str] = set()
    grouped_runs: set[str] = set()
    for entry in payload.get("comparisons", []):
        required = {"id", "runs", "baseline"}
        if (
            not isinstance(entry, dict)
            or not required.issubset(entry)
            or not set(entry).issubset(required | {"baseline_mode"})
        ):
            raise ResultError(f"{path}: each comparison requires id, runs, baseline, and optional baseline_mode")
        if entry.get("baseline_mode", "shared") not in ("shared", "per-run"):
            raise ResultError(f"{path}: comparison baseline_mode must be shared or per-run")
        comparison_id, run_ids, baseline = entry["id"], entry["runs"], entry["baseline"]
        if not isinstance(comparison_id, str) or not comparison_id:
            raise ResultError(f"{path}: comparison IDs must be non-empty strings")
        if comparison_id in seen_comparisons:
            raise ResultError(f"{path}: duplicate comparison {comparison_id}")
        if (
            not isinstance(run_ids, list)
            or len(run_ids) < 2
            or any(not isinstance(run_id, str) or not run_id for run_id in run_ids)
            or len(set(run_ids)) != len(run_ids)
        ):
            raise ResultError(f"{path}: comparison runs must contain at least two unique run IDs")
        if not isinstance(baseline, str) or baseline not in run_ids:
            raise ResultError(f"{path}: comparison baseline must identify one of its runs")
        unknown_runs = set(run_ids) - known_runs
        if unknown_runs:
            raise ResultError(f"{path}: comparison contains unknown run {sorted(unknown_runs)[0]}")
        unpromoted_runs = set(run_ids) - promoted_runs
        if unpromoted_runs:
            raise ResultError(f"{path}: comparison contains unpromoted run {sorted(unpromoted_runs)[0]}")
        duplicate_runs = set(run_ids) & grouped_runs
        if duplicate_runs:
            raise ResultError(f"{path}: run belongs to multiple comparisons: {sorted(duplicate_runs)[0]}")
        seen_comparisons.add(comparison_id)
        grouped_runs.update(run_ids)
    measurements = payload.get("measurement_groups", [])
    if not isinstance(measurements, list):
        raise ResultError(f"{path}: measurement_groups must be a list")
    by_id = {result["run"]["id"]: result for result in results}
    anchors: set[str] = set()
    for group in measurements:
        if not isinstance(group, dict) or set(group) != {"anchor", "baseline", "optimization", "note"}:
            raise ResultError(f"{path}: invalid measurement group")
        anchor = group["anchor"]
        if not isinstance(anchor, str) or anchor not in promoted_runs or anchor in anchors:
            raise ResultError(f"{path}: measurement anchor must be unique and promoted")
        anchors.add(anchor)
        if not isinstance(group["note"], str) or not group["note"]:
            raise ResultError(f"{path}: measurement group requires a note")
        reference = by_id[anchor]
        for role in ("baseline", "optimization"):
            ids = group[role]
            if (
                not isinstance(ids, list)
                or not ids
                or any(not isinstance(run_id, str) or run_id not in by_id for run_id in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ResultError(f"{path}: measurement runs must be unique known IDs")
            for run_id in ids:
                record = by_id[run_id]
                if bool(record.get("optimization")) != (role == "optimization"):
                    raise ResultError(f"{path}: measurement run has the wrong role")
                if record["subbenchmark"]["id"] != reference["subbenchmark"]["id"] or record["run"].get(
                    "model"
                ) != reference["run"].get("model"):
                    raise ResultError(f"{path}: measurements must share subbenchmark and model")
        if anchor not in group["optimization"]:
            raise ResultError(f"{path}: measurement group must include its anchor optimization")
    return payload


def _exclude_dashboard_splits(results: list[dict[str, Any]], exclusions: list[dict[str, str]]) -> None:
    """Remove curated invalid split evidence from the generated dashboard payload."""
    excluded = {(entry["benchmark"], entry["split"]) for entry in exclusions}
    if not excluded:
        return
    for result in results:
        benchmark = result["run"]["benchmark"].partition("@")[0]
        splits = {split for family, split in excluded if family == benchmark}
        if not splits:
            continue
        recorded_results = _as_mapping(result.get("results"))
        recorded_splits = _as_mapping(recorded_results.get("splits"))
        for split in splits:
            recorded_splits.pop(split, None)
        failures = recorded_results.get("failures")
        if isinstance(failures, list):
            recorded_results["failures"] = [
                failure for failure in failures if not isinstance(failure, dict) or failure.get("split") not in splits
            ]
        optimization = _as_mapping(result.get("optimization"))
        for split in splits:
            _as_mapping(result.get("repeat_evaluations")).pop(split, None)
        for role in ("baseline_evaluations", "selected_evaluations"):
            for split in splits:
                _as_mapping(optimization.get(role)).pop(split, None)
        for candidate in optimization.get("candidates", []):
            evaluations = _as_mapping(candidate.get("evaluations"))
            for split in splits:
                evaluations.pop(split, None)
                _as_mapping(candidate.get("evaluation_history")).pop(split, None)


def _attempt_statistics(evaluation: dict[str, Any], task_ids: list[str]) -> dict[str, float | int] | None:
    """Summarize complete comparable attempts using the recorded scoring policy."""
    tasks = evaluation.get("tasks", [])
    primary = evaluation.get("primary_metric", {})
    if primary and primary.get("adapter") != "default_reward_v1":
        return None
    if not tasks or not task_ids or any(task.get("attempt") is None for task in tasks):
        return None
    if evaluation.get("expected_trials") is not None and evaluation["expected_trials"] != len(tasks):
        return None
    groups: dict[int, dict[str, float]] = {}
    errors_are_zero = evaluation.get("aggregation") in (
        "mean over expected trials",
        "mean over all recorded trials; errored trials count as zero",
    )
    for task in tasks:
        attempt, identifier = task["attempt"], task["id"]
        group = groups.setdefault(attempt, {})
        if identifier in group or task.get("outcome") == "missing":
            return None
        reward = task.get("reward")
        if task.get("outcome") == "errored":
            if not errors_are_zero:
                return None
            reward = 0.0
        if type(reward) not in (int, float) or not math.isfinite(reward):
            return None
        group[identifier] = reward
    if len(groups) < 2 or any(set(group) != set(task_ids) for group in groups.values()):
        return None
    means = [mean(group.values()) for group in groups.values()]
    sample_variance = variance(means)
    return {"n": len(means), "mean": mean(means), "variance": sample_variance, "sd": math.sqrt(sample_variance)}


def _task_repeat_statistics(evaluation: dict[str, Any], task_ids: list[str]) -> dict[str, float | int | str] | None:
    """Estimate complete-run reward variance from independent repeats of fixed tasks."""
    tasks = evaluation.get("tasks", [])
    metric = evaluation.get("primary_metric", {})
    if (
        not metric
        and isinstance(evaluation.get("metric"), str)
        and evaluation.get("aggregation")
        in (
            "mean over expected trials",
            "mean over all recorded trials; errored trials count as zero",
        )
    ):
        metric = {"adapter": "default_reward_v1", "id": "mean_reward_over_expected", "value": evaluation.get("score")}
    if (
        not task_ids
        or len(task_ids) != len(set(task_ids))
        or not tasks
        or (
            evaluation.get("expected_trials")
            if evaluation.get("expected_trials") is not None
            else evaluation.get("total_trials")
        )
        != len(tasks)
        or metric.get("adapter") != "default_reward_v1"
        or metric.get("id") != "mean_reward_over_expected"
    ):
        return None
    groups: dict[str, list[float]] = {identifier: [] for identifier in task_ids}
    seen: set[str] = set()
    for task in tasks:
        identifier, trial = task.get("id"), task.get("trial_id")
        reward = 0.0 if task.get("outcome") == "errored" else task.get("reward")
        if (
            identifier not in groups
            or not isinstance(trial, str)
            or trial in seen
            or task.get("outcome") not in {"scored", "failed", "partial", "successful", "errored"}
            or type(reward) not in (int, float)
            or not math.isfinite(reward)
        ):
            return None
        seen.add(trial)
        groups[identifier].append(reward)
    counts = {len(rewards) for rewards in groups.values()}
    if len(counts) != 1 or min(counts) < 2:
        return None
    score = mean(mean(rewards) for rewards in groups.values())
    recorded_mean = metric.get("value")
    if type(recorded_mean) not in (int, float) or not math.isclose(score, recorded_mean, rel_tol=1e-12, abs_tol=1e-12):
        return None
    estimated_variance = sum(variance(rewards) for rewards in groups.values()) / len(groups) ** 2
    return {
        "n": counts.pop(),
        "mean": score,
        "variance": estimated_variance,
        "sd": math.sqrt(estimated_variance),
        "method": "independent-task-repeats",
    }


def _attach_attempt_statistics(records: list[dict[str, Any]], results_dir: Path) -> None:
    """Attach derived attempt statistics to dashboard payloads without editing source records."""
    for record in records:
        optimization = record.get("optimization", {})
        manifests = record["subbenchmark"].get("task_ids", {})
        evaluations = [candidate.get("evaluations", {}) for candidate in optimization.get("candidates", [])]
        evaluations.extend(optimization.get(role, {}) for role in ("baseline_evaluations", "selected_evaluations"))
        evaluations.append(record.get("results", {}).get("splits", {}))
        for splits in evaluations:
            for split, evaluation in splits.items():
                stats = _attempt_statistics(evaluation, manifests.get(split, []))
                if stats is not None:
                    evaluation["attempt_statistics"] = stats
                else:
                    repeat_stats = _task_repeat_statistics(evaluation, manifests.get(split, []))
                    if repeat_stats is not None:
                        evaluation["task_repeat_statistics"] = repeat_stats
        evidence_name = "verified-test-repeats.json"
        digest = record.get("artifacts", {}).get("additive_evidence_sha256", {}).get(evidence_name)
        if not digest:
            continue
        run = record["run"]
        path = _result_path(results_dir, run["benchmark"], run["profile"], run["id"]).parent / evidence_name
        if not path.is_file() or _sha256(path) != digest:
            raise ResultError(f"Repeated-attempt evidence hash mismatch: {path}")
        evidence = _read_json(path)
        if (
            evidence.get("split") != "test"
            or evidence.get("benchmark", "").partition("@")[0] != run["benchmark"].partition("@")[0]
        ):
            raise ResultError(f"Repeated-attempt evidence scope mismatch: {path}")
        repeats = {}
        for role in ("baseline", "winner"):
            entry = evidence[role]
            tasks = [
                {
                    "id": trial["task_id"],
                    "attempt": repetition["attempt"],
                    "reward": trial["reward"],
                    "outcome": "errored" if trial["error_type"] else "scored",
                }
                for repetition in entry["repetitions"]
                for trial in repetition["trials"]
            ]
            stats = _attempt_statistics(
                {
                    "tasks": tasks,
                    "expected_trials": entry["summary"]["expected_trials"],
                    "aggregation": "mean over expected trials",
                },
                manifests.get("test", []),
            )
            if stats is None:
                raise ResultError(f"Incomplete or noncomparable repeated-attempt evidence: {path}")
            repeats[role] = stats
        record["repeat_evaluations"] = {"test": repeats}


def _baseline_repetitions(records: list[dict[str, Any]], measurements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize curated complete baseline evaluations with matching runtime contracts."""
    selected = {identifier for group in measurements for identifier in group["baseline"]}
    groups: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for record in records:
        run = record["run"]
        if run["id"] not in selected or record.get("optimization") or run["status"] != "completed":
            continue
        config = record["experiment"]["resolved_config"]
        source = record["source"]
        revisions = [source.get(key) for key in ("baseline_commit", "registry_commit", "experimenter_commit")]
        if not all(revisions):
            continue
        contract = {
            key: value
            for key, value in config.items()
            if key not in ("fingerprint", "profile_name", "workspace", "repeat_evaluation")
        }
        for split, evaluation in record["results"]["splits"].items():
            metric = evaluation.get("primary_metric", {})
            score = metric.get("value")
            expected = evaluation.get("expected_trials", metric.get("expected_trials"))
            observed = evaluation.get("observed_trials", metric.get("measured_trials"))
            task_ids = record["subbenchmark"]["task_ids"].get(split, [])
            attempts = config.get("profile", {}).get("evaluation_attempts", 1)
            if (
                type(score) not in (int, float)
                or not math.isfinite(score)
                or not task_ids
                or expected != len(task_ids) * attempts
                or observed != expected
            ):
                continue
            key = _json_digest(
                [
                    run["benchmark"],
                    run["baseline"],
                    run["model"],
                    record["subbenchmark"]["id"],
                    revisions,
                    contract,
                    split,
                    metric.get("id"),
                    config.get("repeat_evaluation", {}).get("contract_sha256"),
                ]
            )
            identity = metric.get("inputs_digest") or record["artifacts"]["summary_sha256"]
            groups.setdefault((key, split), {})[identity] = record
    summaries = []
    for (_, split), members in groups.items():
        if len(members) < 2:
            continue
        runs = list(members.values())
        first = runs[0]
        scores = [record["results"]["splits"][split]["primary_metric"]["value"] for record in runs]
        sample_variance = variance(scores)
        summaries.append(
            {
                "benchmark": first["run"]["benchmark"].partition("@")[0],
                "subbenchmark": first["subbenchmark"]["id"],
                "model": first["run"]["model"],
                "baseline": first["run"]["baseline"],
                "split": split,
                "stats": {
                    "n": len(scores),
                    "mean": mean(scores),
                    "variance": sample_variance,
                    "sd": math.sqrt(sample_variance),
                },
                "runs": [record["run"]["id"] for record in runs],
            }
        )
    return summaries


def _compact_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Keep evaluation scores and coverage without embedding trial details."""
    keys = (
        "score",
        "score_including_errors",
        "score_excluding_errors",
        "error_count",
        "total_trials",
        "expected_trials",
        "observed_trials",
        "metric",
        "aggregation",
        "source",
        "attempt_statistics",
        "task_repeat_statistics",
    )
    tasks = evaluation.get("tasks", [])
    return {
        **{key: evaluation[key] for key in keys if key in evaluation},
        "task_coverage": {
            "total": len(tasks),
            "scored": sum(
                isinstance(task.get("reward"), (int, float)) and task.get("outcome") not in ("errored", "missing")
                for task in tasks
            ),
        },
    }


def _dashboard_summary(record: dict[str, Any]) -> dict[str, Any]:
    """Retain summary semantics without task bodies, ledgers, or full configuration."""

    def pick(value: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
        return {key: value[key] for key in keys if key in value}

    sub = record["subbenchmark"]
    config = record.get("experiment", {}).get("resolved_config", {})
    summary = {
        "run": record["run"],
        **pick(record, ("repeat_evaluations",)),
        "source": record.get("source", {}),
        "artifacts": pick(record.get("artifacts", {}), ("summary_sha256",)),
        "experiment": {
            "resolved_config": {
                **pick(config, ("experimenter_repository",)),
                "registry": pick(config.get("registry", {}), ("repository",)),
                "experimenter_checkout": pick(config.get("experimenter_checkout", {}), ("repository",)),
                "baseline": {"source": pick(config.get("baseline", {}).get("source", {}), ("repository",))},
                "environment": pick(
                    config.get("environment", {}),
                    ("JUDGE_MODEL", "AUT_REASONING_EFFORT", "TAU2_USER_MODEL", "TAU2_NL_ASSERTIONS_MODEL"),
                ),
            }
        },
        "subbenchmark": {
            **pick(sub, ("id", "name", "aliases")),
            "protocol": pick(sub.get("protocol", {}), ("benchmark", "metric")),
            "task_counts": {split: len(ids) for split, ids in sub.get("task_ids", {}).items()},
        },
        "results": {
            "splits": {
                split: {
                    **pick(
                        value,
                        (
                            "primary_metric",
                            "mean_reward_over_expected",
                            "expected_trials",
                            "observed_trials",
                            "harness_error_count",
                            "task_repeat_statistics",
                        ),
                    ),
                    **(_compact_evaluation(value) if "score" in value else {}),
                }
                for split, value in record.get("results", {}).get("splits", {}).items()
            }
        },
    }
    optimization = record.get("optimization")
    if optimization:
        candidates = optimization["candidates"]
        selected = {
            optimization.get("baseline"),
            optimization.get("winner"),
            (optimization.get("holdout_selection") or {}).get("candidate"),
        }
        # Retain the validation-selected holdout candidate and strongest observed
        # evidence, including the baseline, across both summary consumers.
        for population in (candidates, [c for c in candidates if c.get("id") != optimization.get("baseline")]):
            scored = [
                c
                for c in population
                if isinstance(c.get("evaluations", {}).get("validation", {}).get("score"), (int, float))
            ]
            if scored:
                selected.add(max(scored, key=lambda c: c["evaluations"]["validation"]["score"]).get("id"))
        compact = []
        for candidate in candidates:
            if candidate.get("id") not in selected:
                continue
            evaluations = {}
            for split, evaluation in candidate.get("evaluations", {}).items():
                evaluations[split] = _compact_evaluation(evaluation)
            compact.append({**pick(candidate, ("id", "round")), "evaluations": evaluations})
        summary["optimization"] = {
            **pick(optimization, ("kind", "name", "run_id", "baseline", "winner", "models", "holdout_selection")),
            "candidate_count": len(candidates),
            "max_round": max((c.get("round", 0) for c in candidates), default=0),
            "candidates": compact,
            **{
                role: {split: _compact_evaluation(evaluation) for split, evaluation in optimization[role].items()}
                for role in ("baseline_evaluations", "selected_evaluations")
                if role in optimization
            },
        }
    return summary


def _publish_dashboard_data(results: list[dict[str, Any]], overview: dict[str, Any], output: Path) -> str:
    """Publish immutable content-addressed payloads so cached pages cannot mix builds."""
    data_dir = output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    def publish(kind: str, payload: Any) -> str:
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        filename = f"{kind}-{hashlib.sha256(data.encode()).hexdigest()}.json"
        (data_dir / filename).write_text(data, encoding="utf-8")
        return f"data/{filename}"

    summaries = []
    benchmarks: dict[str, list[dict[str, Any]]] = {}
    routes = {}
    for record in results:
        summary = _dashboard_summary(record)
        summary["detail_path"] = publish("run", record)
        summaries.append(summary)
        family = record["run"]["benchmark"].partition("@")[0]
        benchmarks.setdefault(family, []).append(summary)
        routes[record["run"]["id"]] = [family, record["subbenchmark"]["id"]]
    selected = {entry["id"] for entry in overview.get("runs", []) if entry["promoted"]}
    for group in overview.get("measurement_groups", []):
        selected.update(group["baseline"])
        selected.update(group["optimization"])
    return publish(
        "overview",
        {
            "records": [record for record in summaries if record["run"]["id"] in selected],
            "benchmarks": {family: publish("benchmark", records) for family, records in benchmarks.items()},
            "routes": routes,
            "overview": overview,
            "repository": _repository_context(results),
            "official": _official_results(EXPERIMENTS_DIR / "dashboard" / "official-results.json"),
        },
    )


def build_dashboard(results_dir: Path, output_dir: Path) -> Path:
    """Build a static dashboard with compact data and on-demand detailed reports."""
    results = load_results(results_dir)
    _attach_attempt_statistics(results, results_dir)
    overview_config = _overview_config(results_dir, results)
    _exclude_dashboard_splits(results, overview_config.get("excluded_splits", []))
    repetitions = _baseline_repetitions(results, overview_config.get("measurement_groups", []))
    if repetitions:
        overview_config["baseline_repetitions"] = repetitions
    output_dir.mkdir(parents=True, exist_ok=True)
    _publish_trace_analysis_reports(results, results_dir, output_dir)
    overview_path = _publish_dashboard_data(results, overview_config, output_dir)
    assets_dir = EXPERIMENTS_DIR / "dashboard"
    template = (assets_dir / "index.html").read_text(encoding="utf-8")
    replacements = {
        "__MANIFEST__": json.dumps({"overview": overview_path}),
        "__GENERATED__": _utc_iso(),
        "__STYLES__": (assets_dir / "styles.css").read_text(encoding="utf-8"),
        "__SCRIPT__": "\n".join(
            (assets_dir / name).read_text(encoding="utf-8")
            for name in ("data.js", "analysis.js", "usage.js", "budget.js", "dashboard.js")
        ),
    }
    # Substitute once so marker-like text in results or assets stays literal.
    rendered = re.sub(
        r"__(?:MANIFEST|GENERATED|STYLES|SCRIPT)__",
        lambda match: replacements[match[0]],
        template,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "index.html"
    output.write_text(rendered, encoding="utf-8")
    return output


def enrich_usage(result_path: Path, family: Path) -> Path:
    """Add usage from matching artifacts without changing result identity or scores."""
    result = _read_json(result_path)
    iteration = family / "iterations" / result["optimization"]["iteration"]
    attach_usage(result, collect_usage(family, iteration, result))
    validate_result(result)
    _write_json(result_path, result)
    return result_path


def enrich_baseline_usage(result_path: Path, family: Path) -> Path:
    """Add usage from hash-verified standalone baseline artifacts."""
    result = _read_json(result_path)
    attach_usage(result, collect_baseline_usage(family, result))
    validate_result(result)
    _write_json(result_path, result)
    return result_path


def restore_result_usage(result_path: Path, previous_result: Path) -> Path:
    """Restore compatible usage while retaining its source record hash."""
    result = _read_json(result_path)
    usage = restore_usage(result, _read_json(previous_result))
    usage["restored_from"]["result_sha256"] = _sha256(previous_result)
    attach_usage(result, usage)
    validate_result(result)
    _write_json(result_path, result)
    return result_path
