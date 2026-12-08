# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned reuse of completed agent-0 evaluations, including their traces."""

import hashlib
import json
import logging
import math
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from harbor.models.job.config import JobConfig

from experimenter.entities import EvaluationResult, RewardRecord, local_path_from_uri
from experimenter.experimenter.components.evaluator.harbor import HarborDataset, trials_from_job_dir
from experimenter.experimenter.components.evaluator.harbor_native import HarborNativeOutcomeEvaluator
from experimenter.experimenter.components.evaluator.remote_harbor import RemoteHarborDatasetBinding
from experimenter.harbor_bridge.contracts import (
    BridgeRuntimeConfig,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
    RunProfile,
)
from experimenter.harbor_bridge.envelopes import (
    ENVELOPE_DESCRIPTOR_FILENAME,
    TrustedEnvelopeDescriptor,
    local_dataset_digest,
    transport_tree_digest,
    tree_digest,
)

logger = logging.getLogger(__name__)

BASELINE_REUSE_WARNING = (
    "No shared baseline supplied; agent-0 will be evaluated independently. "
    "Reusing a baseline with --reuse-baseline-from is strongly recommended when comparing methods "
    "so starting validation and test scores are consistent."
)
BASELINE_REUSE_REQUIRED = (
    "This contract sets require_shared_baseline: true; pass --reuse-baseline-from <baseline-family>."
)


def optimizer_baseline_paths(source: Path) -> list[Path]:
    """Locate published baseline candidate records in an optimizer experiment."""
    return [
        path
        for root in (source, source / "openshell-live")
        if (path := root / "eval-and-optimize/candidates/agent-0.json").is_file()
    ]


def reusable_optimizer_iterations(source: Path) -> list[Path]:
    """Locate iterations with held-out evidence and an optimizer baseline."""
    return [
        path.parent.parent
        for path in sorted((source / "iterations").glob("*/baseline/summary.json"))
        if (path.parent.parent / "optimizer.json").is_file()
        or optimizer_baseline_paths(path.parent.parent / "experiment")
    ]


def validate_optimizer_validation(source: Path, *, task_ids: list[str], attempts: int) -> None:
    """Require a complete baseline validation record before reuse."""
    paths = optimizer_baseline_paths(source)
    if len(paths) != 1:
        raise ValueError("Reusable optimizer validation requires exactly one baseline candidate record")
    candidate = json.loads(paths[0].read_text())
    if candidate["label"] != "agent-0" or candidate.get("ancestor") is not None:
        raise ValueError("Reusable optimizer validation must belong to agent-0")
    record = RewardRecord.model_validate(candidate.get("rewards", {}).get("validation"))
    if (
        Counter(trial.task_id for trial in record.trials) != Counter({task: attempts for task in task_ids})
        or len({trial.id for trial in record.trials}) != len(record.trials)
        or any(trial.status == "completed" and trial.trace is None for trial in record.trials)
    ):
        raise ValueError("Reusable optimizer validation has incomplete tasks, attempts, or traces")
    reward = (record.metrics or {}).get("reward")
    if reward is None or not math.isfinite(float(reward)):
        raise ValueError("Reusable optimizer validation requires a finite reward")


def agent_source_digest(agent_dir: Path) -> str:
    """Hash the baseline's source files, excluding local runtime caches."""
    digest = hashlib.sha256()
    excluded = {".git", ".runtime-cache", ".venv", "__pycache__"}
    paths = sorted(
        path
        for path in agent_dir.rglob("*")
        if path.is_file() and not any(part in excluded for part in path.relative_to(agent_dir).parts)
    )
    for path in paths:
        digest.update(path.relative_to(agent_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def stage_prepared_baseline(
    source: Path,
    destination: Path,
    *,
    sandbox_input: Path,
    catalog_root: Path,
    agent_env: dict[str, str],
    registry_provenance: dict[str, object] | None = None,
) -> None:
    """Bind a shared baseline's train and validation evidence to the prepared run."""
    splits: tuple[Literal["train", "validation"], ...] = ("train", "validation")
    binding: TrustedEnvelopeDescriptor | RemoteHarborDatasetBinding
    for split in splits:
        if split == "train":
            binding = TrustedEnvelopeDescriptor.model_validate_json(
                (sandbox_input / "datasets/train" / ENVELOPE_DESCRIPTOR_FILENAME).read_text()
            )
        else:
            binding = RemoteHarborDatasetBinding.model_validate_json(
                (sandbox_input / "datasets/validation.binding.json").read_text()
            )
        stage_standalone_baseline(
            source,
            destination,
            agent_dir=sandbox_input / "agent",
            agent_env=agent_env,
            split=split,
            registry_provenance=registry_provenance,
            dataset=HarborDataset.from_path(
                catalog_root / "envelopes" / binding.envelope_id / "dataset", dataset_id=split
            ),
            envelope=EvaluationEnvelope(
                id=binding.envelope_id,
                digest=binding.envelope_digest,
                tasks=[EnvelopeTask(task_id=task.task_id) for task in binding.tasks],
            ),
        )


def stage_standalone_baseline(
    source: Path,
    destination: Path,
    *,
    agent_dir: Path,
    dataset: HarborDataset,
    envelope: EvaluationEnvelope,
    agent_env: dict[str, str] | None = None,
    split: Literal["train", "validation"] = "validation",
    registry_provenance: dict[str, object] | None = None,
) -> None:
    """Stage a shared baseline split's results, traces, and allowed diagnostics."""
    config = yaml.safe_load((source / "resolved-config.yaml").read_text())
    if config["baseline"]["sha256"] != agent_source_digest(agent_dir):
        raise ValueError(f"Shared baseline {split} agent source differs from the requested evaluation")
    if config.get("environment", {}) != (agent_env or {}):
        raise ValueError(f"Shared baseline {split} agent environment differs from the requested evaluation")
    task_ids = [task.task_id for task in envelope.tasks]
    if Counter(config["task_ids"][split]) != Counter(task_ids):
        raise ValueError(f"Shared baseline {split} task selection differs from the requested evaluation")
    summary = json.loads((source / "baseline/summary.json").read_text())
    job_name = summary["splits"][split]["job_name"]
    if not isinstance(job_name, str) or Path(job_name).name != job_name:
        raise ValueError(f"Shared baseline {split} has an invalid job name")
    job = source / "baseline/results" / job_name
    recorded = JobConfig.model_validate_json((job / "config.json").read_text())
    dataset_path = config.get("benchmark", {}).get("dataset")
    registry = config.get("registry", {})
    recorded_digest = registry.get("digests", {}).get("local_dataset")
    if isinstance(dataset_path, str) and isinstance(recorded_digest, str):
        original_dataset = Path(dataset_path)
        if not original_dataset.is_dir() or local_dataset_digest(original_dataset) != recorded_digest:
            raise ValueError(f"Shared baseline {split} historical task inputs are missing or changed")
    else:
        expected_provenance = {
            "dataset": dataset_path,
            "resolved_commit": registry.get("resolved_commit"),
            "digests": registry.get("digests"),
        }
        commit = expected_provenance["resolved_commit"]
        digests = expected_provenance["digests"]
        if (
            not isinstance(dataset_path, str)
            or not dataset_path
            or not isinstance(commit, str)
            or re.fullmatch(r"[0-9a-f]{40}", commit) is None
            or not isinstance(digests, dict)
            or not digests
            or any(
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in digests.values()
            )
            or registry_provenance != expected_provenance
        ):
            raise ValueError(f"Shared baseline {split} lacks verified registry provenance")
        paths = [entry.path for entry in recorded.datasets if entry.path is not None]
        if len(paths) != 1 or not paths[0].is_dir():
            raise ValueError(f"Shared baseline {split} historical task inputs are missing or ambiguous")
        original_dataset = paths[0]
    for task in dataset.tasks:
        current = local_path_from_uri(task.uri, context="Shared baseline task")
        original = original_dataset / task.id
        if not original.is_dir() or transport_tree_digest(original) != transport_tree_digest(current):
            raise ValueError(f"Shared baseline {split} task contents differ: {task.id}")
    policy = RunProfile(
        attempts=recorded.n_attempts,
        concurrency=recorded.n_concurrent_trials,
        retry=recorded.retry,
        quiet=recorded.quiet,
        force_build=recorded.environment.force_build,
        agent_timeout_multiplier=recorded.agent_timeout_multiplier or 1.0,
        verifier_timeout_multiplier=recorded.verifier_timeout_multiplier or 1.0,
        setup_timeout_multiplier=recorded.agent_setup_timeout_multiplier or 1.0,
        build_timeout_multiplier=recorded.environment_build_timeout_multiplier or 1.0,
        artifacts=tuple(artifact if isinstance(artifact, str) else artifact.source for artifact in recorded.artifacts),
        allowed_hosts=tuple(host for agent in recorded.agents for host in (agent.extra_allowed_hosts or [])),
    )
    trials = [trial for trial in trials_from_job_dir(job, dataset.tasks) if trial.task_id in task_ids]
    expected = Counter({task_id: policy.attempts for task_id in task_ids})
    if Counter(trial.task_id for trial in trials) != expected or len({trial.id for trial in trials}) != len(trials):
        raise ValueError(f"Shared baseline {split} does not contain every configured task attempt")
    if any(trial.status == "completed" and trial.trace is None for trial in trials):
        raise ValueError(f"Shared baseline {split} is missing collected traces")
    target = destination / f"agent-0-{split}"
    if (target / "metadata.json").is_file():
        return
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    try:
        trial_tasks: dict[str, str] = {}
        for trial in trials:
            original = local_path_from_uri(trial.resources["result"].uri, context="Shared baseline result").parent
            trial_tasks[original.name] = trial.task_id
            for key, resource in trial.resources.items():
                if (
                    key != "result"
                    and not key.startswith("trace:")
                    and not (split == "train" and key.startswith(("log:", "artifact:")))
                ):
                    continue
                path = local_path_from_uri(resource.uri, context="Shared baseline evidence")
                copied = target / "trials" / original.name / path.relative_to(original)
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, copied)
        metadata = {
            "standalone_baseline": True,
            "trial_tasks": trial_tasks,
            "envelope": envelope.model_dump(mode="json"),
            "agent_digest": tree_digest(agent_dir, exclude={"architecture.md"}),
            "profile": policy.model_dump(mode="json"),
            "source": str(source.resolve()),
        }
        (target / "metadata.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
    except BaseException:
        shutil.rmtree(target)
        raise


def recorded_force_build(job: Path) -> bool:
    """Read actual trial policy; Harbor job summaries may omit the environment."""
    policies: set[bool] = set()
    for path in job.glob("*/result.json"):
        value = json.loads(path.read_text())["config"]["environment"]["force_build"]
        if type(value) is not bool:
            raise ValueError(f"Reusable baseline has an invalid force_build policy: {path}")
        policies.add(value)
    if len(policies) != 1:
        raise ValueError(f"Reusable baseline must have one recorded image policy: {job}")
    return policies.pop()


def stage_baseline_evaluations(source: Path, destination: Path, *, validation_only: bool = False) -> None:
    """Stage published baseline trials only; never copy analyses or optimizer checkpoints."""
    bridge = source / "openshell-runtime" / "host" / "bridge"
    runtime = BridgeRuntimeConfig.model_validate_json((bridge / "runtime-config.json").read_text())
    profile = RunProfile(
        attempts=runtime.standard_attempts,
        concurrency=runtime.standard_concurrency,
        retry=runtime.standard_retry,
        quiet=runtime.standard_quiet,
        force_build=runtime.standard_force_build,
        agent_timeout_multiplier=runtime.standard_agent_timeout_multiplier,
        verifier_timeout_multiplier=runtime.standard_verifier_timeout_multiplier,
        setup_timeout_multiplier=runtime.standard_setup_timeout_multiplier,
        build_timeout_multiplier=runtime.standard_build_timeout_multiplier,
        trace_format=runtime.standard_trace_format,
        artifacts=tuple(runtime.standard_artifacts),
        allowed_hosts=tuple(runtime.allowed_hosts),
    )
    control_baseline = source / "coding-agent-baseline.json"
    control_submission = None
    if validation_only and control_baseline.is_file():
        record = json.loads(control_baseline.read_text())
        if record["status"] == "completed":
            control_submission = EvaluationSubmission.model_validate(record["submission"])
    submissions: list[tuple[Path, EvaluationSubmission]] = []
    for path in sorted((bridge / "jobs").glob("*/submission.json")):
        submission = EvaluationSubmission.model_validate_json(path.read_text())
        if submission.run_profile != "standard" or (
            submission.candidate_label != "agent-0" and submission != control_submission
        ):
            continue
        if validation_only and submission.envelope.id.split("-", 1)[0] != "validation":
            continue
        if control_submission is not None and submission != control_submission:
            continue
        submissions.append((path, submission))
    if validation_only and len(submissions) != 1:
        raise ValueError("Reusable validation requires exactly one agent-0 validation evaluation")
    for path, submission in submissions:
        executed_profile = profile.model_copy(
            update={"force_build": recorded_force_build(path.parent / "results" / submission.request_id)}
        )
        job = (
            source
            / "eval-and-optimize"
            / "results"
            / submission.request_id
            / "artifacts"
            / "results"
            / submission.request_id
        )
        if not job.is_dir():
            exports = list(path.parent.glob(f"artifacts-export-*/results/{submission.request_id}"))
            if len(exports) != 1:
                raise ValueError(f"Reusable baseline trial artifacts are missing or ambiguous: {job}")
            job = exports[0]
        target = destination / ("agent-0-validation" if validation_only else submission.request_id)
        if (target / "metadata.json").is_file():
            # A restart may prepare the same host bridge again. Its trusted snapshot
            # has already been copied; requests still validate it below before use.
            continue
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        try:
            shutil.copytree(job, target / "trials")
            metadata = {
                "submission": submission.model_dump(mode="json"),
                # Architecture documentation is generated afresh and is not executed.
                "agent_digest": tree_digest(path.parent / "candidate", exclude={"architecture.md"}),
                "profile": executed_profile.model_dump(mode="json"),
                "source": str(source.resolve()),
            }
            (target / "metadata.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
        except BaseException:
            shutil.rmtree(target)
            raise


async def reuse_baseline_evaluation(
    root: Path | None,
    *,
    submission: EvaluationSubmission,
    profile: RunProfile,
    candidate_dir: Path,
    dataset: HarborDataset,
    work_dir: Path,
) -> EvaluationResult | None:
    """Reuse an exact task/policy/source match or reject it before any model calls."""
    if root is None or submission.candidate_label != "agent-0":
        return None
    split = submission.envelope.id.split("-", 1)[0]
    baseline_split = split in {"train", "validation"}
    if split == "validation" and submission.run_profile != "standard":
        raise ValueError("Shared agent-0 validation requires the standard evaluation profile")
    if submission.run_profile != "standard" and split != "train":
        return None
    snapshot = root / submission.request_id
    if baseline_split and not snapshot.is_dir():
        snapshot = root / f"agent-0-{split}"
        if not snapshot.is_dir():
            raise ValueError(f"Reusable baseline {split} evidence is missing")
    if not snapshot.is_dir():
        return None
    metadata = json.loads((snapshot / "metadata.json").read_text())
    standalone = metadata.get("standalone_baseline", False)
    if standalone:
        previous_envelope = EvaluationEnvelope.model_validate(metadata["envelope"])
    else:
        previous = EvaluationSubmission.model_validate(metadata["submission"])
        if previous.run_profile != submission.run_profile:
            raise ValueError("Reusable baseline run profile differs from the requested evaluation")
        previous_envelope = previous.envelope
    requested_tasks = {task.task_id for task in submission.envelope.tasks}
    matches = previous_envelope == submission.envelope
    if split == "train":
        matches = (
            previous_envelope.id == submission.envelope.id
            and previous_envelope.digest == submission.envelope.digest
            and requested_tasks.issubset(task.task_id for task in previous_envelope.tasks)
        )
    if not matches:
        raise ValueError("Reusable baseline task envelope differs from the requested evaluation")
    recorded_profile = RunProfile.model_validate(metadata["profile"])
    if not standalone and recorded_profile.model_copy(update={"concurrency": profile.concurrency}) != profile:
        raise ValueError("Reusable baseline evaluation policy differs from the requested evaluation")
    if metadata["agent_digest"] != tree_digest(candidate_dir, exclude={"architecture.md"}):
        raise ValueError("Reusable baseline agent source differs from agent-0")
    destination = work_dir / "reused-baseline"
    if not destination.exists():
        temporary = destination.with_name(".reused-baseline.partial")
        if temporary.exists():
            shutil.rmtree(temporary)
        trial_tasks: dict[str, str] | None = metadata.get("trial_tasks")
        if trial_tasks is None:
            shutil.copytree(snapshot / "trials", temporary)
        else:
            temporary.mkdir(parents=True)
            for directory, task_id in trial_tasks.items():
                if task_id in requested_tasks:
                    shutil.copytree(snapshot / "trials" / directory, temporary / directory)
        temporary.rename(destination)
    trials = trials_from_job_dir(destination, dataset.tasks)
    if split == "train":
        task_order = {task.task_id: index for index, task in enumerate(submission.envelope.tasks)}
        trials = [trial for trial in trials if trial.task_id in requested_tasks]
        trials.sort(key=lambda trial: task_order[trial.task_id])
    expected = Counter({task.id: recorded_profile.attempts for task in dataset.tasks})
    if Counter(trial.task_id for trial in trials) != expected or any(
        trial.status not in {"completed", "failed"} for trial in trials
    ):
        raise ValueError("Reusable baseline does not contain all configured attempts for every task")
    metrics = await HarborNativeOutcomeEvaluator().aggregate_results(trials)
    completed = [trial for trial in trials if trial.status == "completed"]
    completed_reward = [trial.metrics["reward"].value for trial in completed if "reward" in trial.metrics]
    logger.info("Reused baseline evaluation %s from %s", submission.request_id, metadata["source"])
    return EvaluationResult(
        id=f"{candidate_dir.name}-{dataset.id}",
        trials=trials,
        aggregate_metrics=metrics,
        metadata={
            "baseline_reuse": metadata["source"],
            **(
                {"baseline_evaluation_policy": metadata["profile"]}
                if standalone or recorded_profile.concurrency != profile.concurrency
                else {}
            ),
            "trial_counts": {"total": len(trials), "completed": len(completed), "errors": len(trials) - len(completed)},
            "reward_metrics": {
                "including_errors": metrics.get("reward"),
                "excluding_errors": sum(completed_reward) / len(completed_reward) if completed_reward else None,
            },
        },
    )
