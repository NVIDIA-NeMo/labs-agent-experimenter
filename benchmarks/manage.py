# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone benchmark entry point, including the legacy direct-run form."""

import asyncio
import fcntl
import hashlib
import json
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import typer
import yaml

from benchmarks import config, results, runner, source, submissions
from benchmarks import run as benchmark_run
from benchmarks.environment import load_environment_file, require_host_environment
from experimenter.entities import DatasetRef
from experimenter.experimenter.components.evaluator.harbor import HarborDataset
from experimenter.presentation import output as presentation


@contextmanager
def _evaluation_lock(evaluation_dir: Path) -> Iterator[None]:
    """Reject competing writers; keep the lock outside movable attempt directories."""
    evaluation_dir.parent.mkdir(parents=True, exist_ok=True)
    with (evaluation_dir.parent / f".{evaluation_dir.name}.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise submissions.SubmissionError(f"Evaluation already active: {evaluation_dir}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _evaluation_attempt_id(evaluation_dir: Path) -> str:
    """Reuse the saved ID, or assign one to an attempt without valid metadata."""
    try:
        saved = json.loads((evaluation_dir / "attempt.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        saved = {}
    attempt_id = saved.get("attempt_id") if isinstance(saved, dict) else None
    if isinstance(attempt_id, str) and re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        return attempt_id
    return uuid4().hex


def record(
    experiment: str,
    *,
    config_path: Path | None = None,
    results_dir: Path | None = None,
    include_incomplete: bool = False,
    include_trace_analysis: bool = True,
    launcher: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    exit_code: int | None = None,
) -> list[Path]:
    """Write local dashboard records without executing analysis or publication."""
    if re.fullmatch(r"exp_[0-9a-f]{32}", experiment):
        directory = submissions._directory(experiment)
        saved = submissions._record(directory)
        snapshot = directory / "benchmark.yaml"
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != saved.get("config_sha256"):
            raise submissions.SubmissionError("Saved benchmark configuration changed; refusing recording")
        output = directory / "output"
        config_path = snapshot
        launcher = "experimenter benchmark"
        attempts = saved.get("attempts", [])
        latest = attempts[-1] if attempts else {}
        started_at = latest.get("started_at")
        finished_at = latest.get("finished_at")
        exit_code = latest.get("exit_code")
    else:
        output = Path(experiment).expanduser().resolve()
    return results.record_artifact_root(
        output,
        results_dir=results_dir or results.DEFAULT_RESULTS_DIR,
        config_path=config_path,
        launcher=launcher or "experimenter benchmark",
        include_incomplete=include_incomplete,
        include_trace_analysis=include_trace_analysis,
        started_at=started_at,
        finished_at=finished_at,
        exit_code=exit_code,
    )


async def evaluate(
    agent: str,
    *,
    split: str,
    experiment: str,
    config_path: Path | None = None,
    env_file: Path | None = None,
    rerun: bool = False,
) -> Path:
    """Run a baseline or saved candidate on one pinned split."""
    load_environment_file(env_file)
    if split not in {"train", "validation", "test"}:
        raise submissions.SubmissionError(f"Invalid split: {split}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", agent) or agent in {".", ".."}:
        raise submissions.SubmissionError(f"Invalid agent label: {agent}")
    legacy = re.fullmatch(r"exp_[0-9a-f]{32}", experiment) is None
    if legacy:
        directory = Path(experiment).expanduser().resolve()
        if not (directory / "index.json").is_file():
            raise submissions.SubmissionError(f"Legacy benchmark output has no index.json: {directory}")
        if config_path is None:
            raise submissions.SubmissionError(
                "Legacy split evaluation requires --config with the original benchmark YAML"
            )
        snapshot = config_path.expanduser().resolve()
    else:
        directory = submissions._directory(experiment)
        record = submissions._record(directory)
        snapshot = directory / "benchmark.yaml"
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != record.get("config_sha256"):
            raise submissions.SubmissionError("Saved benchmark configuration changed; refusing split evaluation")
    contract = config.load_experiment_config(snapshot)
    require_host_environment(contract.envs_from_host)
    loaded, git_repository = source.load_contract_sources(contract)
    runner.validate_registry_links(loaded)
    benchmark = runner.select_benchmarks(loaded, contract.benchmark_name, False)[0]
    baselines = runner.select_baselines(loaded, benchmark, contract.baselines)
    if len(baselines) != 1:
        raise submissions.SubmissionError(
            "Split evaluation requires an experiment with exactly one configured baseline"
        )
    baseline = baselines[0]
    if legacy:
        index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        pairings = index.get("pairings") if isinstance(index, dict) else None
        if (
            not isinstance(pairings, list)
            or len(pairings) != 1
            or not isinstance(pairings[0], dict)
            or pairings[0].get("benchmark") != benchmark.reference
            or pairings[0].get("baseline") != baseline.reference
            or pairings[0].get("profile") != contract.profile_name
            or index.get("registry_commit") != loaded.resolved_commit
            or index.get("iteration") != contract.iteration
        ):
            raise submissions.SubmissionError("Benchmark config does not match the legacy run index")
    runner.validate_required_images(benchmark, contract.required_benchmark_images)
    metadata = await runner._dataset_metadata(loaded, benchmark)
    tasks = runner._selected_tasks(contract.profile, metadata)
    output = directory if legacy else directory / "output"
    family = output / benchmark.id / contract.profile_name / baseline.id
    if legacy:
        locked_path = family / "resolved-config.yaml"
        try:
            locked = yaml.safe_load(locked_path.read_text(encoding="utf-8"))
        except OSError as error:
            raise submissions.SubmissionError(f"Legacy run is missing its resolved config: {locked_path}") from error
        if (
            not isinstance(locked, dict)
            or locked.get("profile") != contract.profile.model_dump(mode="json")
            or locked.get("task_ids") != tasks
        ):
            raise submissions.SubmissionError("Benchmark config does not match the legacy run's saved profile or tasks")
    if agent == "agent-0":
        agent_dir = runner._materialize_baseline(baseline, git_repository, contract.cache_dir).agent_dir
    else:
        family = family / "iterations" / f"iteration-{contract.iteration:04d}" / "experiment"
        for location in (family / "eval-and-optimize", family / "openshell-live" / "eval-and-optimize"):
            agents = (location / "agents").resolve()
            candidate = (agents / agent).resolve()
            if candidate.is_relative_to(agents) and candidate.is_dir():
                agent_dir = candidate
                break
        else:
            raise submissions.SubmissionError(f"Saved agent {agent!r} was not found in experiment {output}")
    dataset_path = await runner._materialize_dataset(loaded, benchmark, contract.cache_dir)
    dataset_path = runner._hydrate_git_task_sources(
        dataset_path,
        tasks,
        metadata,
        registry_repository=loaded.repository,
        registry_commit=loaded.resolved_commit,
        git_repository=git_repository,
        cache_dir=contract.cache_dir,
    )
    role_paths = runner._materialize_role_datasets(dataset_path, tasks, contract.cache_dir)
    dataset = HarborDataset.from_ref(DatasetRef(uri=str(role_paths[split]), metadata={"id": split}))
    runner._build_required_images(benchmark, loaded.root)
    await runner._validate_datasets({split: dataset}, contract.allowed_hosts)
    evaluation_dir = output / "evaluations" / agent / split
    summary_path = evaluation_dir / "summary.json"
    with _evaluation_lock(evaluation_dir):
        if evaluation_dir.is_symlink():
            raise submissions.SubmissionError(f"Evaluation directory is a symlink: {evaluation_dir}")
        if evaluation_dir.exists() and not rerun:
            if summary_path.is_file():
                presentation().receipt(f"Reusing saved evaluation: {summary_path}")
                saved = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and (saved.get("harness_error_count") or saved.get("missing_trials")):
                    presentation().warning(
                        "Saved evaluation has harness errors or missing trials; use --rerun to retry."
                    )
                return summary_path
            raise submissions.SubmissionError(
                f"Evaluation has no completed summary: {evaluation_dir}. Use --rerun to preserve it and start again."
            )
        if evaluation_dir.exists():
            history = evaluation_dir.parent / f"{split}-history"
            if history.is_symlink():
                raise submissions.SubmissionError(f"Evaluation history directory is a symlink: {history}")
            history.mkdir(exist_ok=True)
            archived = history / f"attempt-{_evaluation_attempt_id(evaluation_dir)}"
            if archived.exists() or archived.is_symlink():
                raise submissions.SubmissionError(
                    f"Evaluation history already exists; refusing to overwrite: {archived}"
                )
            evaluation_dir.rename(archived)
            presentation().receipt(f"Preserved previous evaluation: {archived}")
        evaluation_dir.mkdir()
        attempt = {
            "schema_version": 1,
            "attempt_id": uuid4().hex,
            "experiment": experiment,
            "agent": agent,
            "split": split,
            "config_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            "registry_commit": loaded.resolved_commit,
            "started_at": datetime.now(UTC).isoformat(),
            "rerun": rerun,
        }
        runner._write_json(evaluation_dir / "attempt.json", attempt)
        summary = await runner._evaluate_split(
            agent_dir=agent_dir,
            dataset=dataset,
            root=evaluation_dir,
            jobs_dir=Path("results"),
            job_name=f"{agent}-{split}",
            attempts=contract.profile.evaluation_attempts,
            concurrency=contract.profile.evaluation_concurrency,
            agent_timeout_multiplier=contract.profile.agent_timeout_multiplier,
            allowed_hosts=contract.allowed_hosts,
            agent_env=dict(contract.environment),
            trace_dir=runner._trace_artifact_source(contract.profile),
        )
        runner._write_json(
            summary_path,
            {**summary, **attempt, "finished_at": datetime.now(UTC).isoformat()},
        )
    return summary_path


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    # Checked-in launchers use `experimenter-benchmark --config ... --output ...`.
    if args and args[0].startswith("-") and args[0] != "--help":
        return asyncio.run(benchmark_run.run(benchmark_run.parse_args(args)))

    from benchmarks import commands  # noqa: PLC0415 - management commands import this module

    app = typer.Typer(no_args_is_help=True)
    commands.register_commands(app)
    try:
        typer.main.get_command(app).main(
            args=["benchmark", *args] if args else ["--help"],
            prog_name="experimenter-benchmark",
            standalone_mode=True,
        )
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
