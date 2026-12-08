# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark management commands mounted under the Experimenter CLI."""

import asyncio
import json
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Group, RenderableType
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from benchmarks import manage, overview, results
from benchmarks import submissions as submission_store
from benchmarks.check import check_contract
from benchmarks.environment import load_environment_file
from experimenter.presentation import PresentationCommand, ReportCommand, command
from experimenter.presentation import output as presentation


def _progress(row: dict[str, Any]) -> str:
    progress = row.get("progress") or {}
    completed = progress.get("completed")
    if completed is None:
        return "-"
    total = progress.get("total")
    return f"{completed}/{total if total is not None else '?'} {progress.get('unit') or 'step'}"


def _watch_phase(row: dict[str, Any]) -> str:
    if row.get("state") == "completed":
        return "Experiment complete" + (f" · winner {row['winner']}" if row.get("winner") else "")
    phase = str(row.get("phase") or "Waiting for phase information")
    progress = row.get("progress") or {}
    total = progress.get("total")
    round_match = re.fullmatch(r"round (\d+): (.+)", phase, flags=re.IGNORECASE)
    if round_match:
        return f"Round {round_match[1]} of at most {total or '?'} · {round_match[2]}"
    if phase == "evaluating candidates" and progress.get("unit") == "round":
        return f"Round {progress.get('completed', '?')} of at most {total or '?'} · evaluating candidates on validation"
    if phase == "final evaluation":
        return f"Final evaluation · comparing baseline and {row.get('winner') or 'selected winner'} on test"
    if phase == "preparing final evaluation":
        return "Final evaluation · preparing held-out test comparison"
    if phase.startswith("codex: "):
        return f"Codex control · {phase.removeprefix('codex: ')}"
    labels = {
        "running": "Preparing experiment",
        "preparing": "Preparing experiment",
        "preparing baseline": "Baseline · preparing agent-0",
        "baseline": "Baseline · evaluating agent-0 on validation",
        "baseline-full": "Baseline · evaluating agent-0 on all selected tasks",
        "scoring": "Scoring candidates",
    }
    return labels.get(phase, phase.replace("_", " ").capitalize())


def _watch_candidate(evaluation: dict[str, Any]) -> str:
    candidate = evaluation.get("display_name") or evaluation.get("candidate") or evaluation["evaluation"]
    role = evaluation.get("role")
    prefix = f"{role.capitalize()} " if role in {"baseline", "winner"} else ""
    split = evaluation.get("split")
    return f"{prefix}{candidate}" + (f" · {split}" if split and split != "test" else "")


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s" if minutes else f"{seconds}s"


def _remember_activity(history: list[dict[str, str]], seen: set[str], event: dict[str, str]) -> None:
    if event["id"] not in seen:
        seen.add(event["id"])
        history.append(event)
        del history[:-4]


def _watch_summary(row: dict[str, Any]) -> str:
    parts = [str(row.get("state")), _watch_phase(row)]
    for evaluation in row.get("trial_progress") or []:
        parts.append(
            f"{_watch_candidate(evaluation)}: {evaluation['completed']}/{evaluation['total']} trials finished"
            + (f" ({evaluation['errors']} harness errors)" if evaluation.get("errors") else "")
        )
    progress = row.get("progress") or {}
    if progress.get("completed") is not None:
        parts.append(f"Overall: {_progress(row)}")
    return " · ".join(parts)


def _watch_text(value: str, *, style: str = "") -> Text:
    return presentation().text(value, style=style, err=True)


def _watch_render(row: dict[str, Any], spinner: Spinner, elapsed: float, unchanged: float) -> Group:
    active = row.get("state") not in {"completed", "failed", "cancelled", "interrupted", "invalid"}
    header = Table.grid(padding=(0, 1))
    header.add_row(spinner if active else _watch_text(str(row.get("state"))), _watch_text(_watch_phase(row)))
    lines: list[RenderableType] = [_watch_text(f"Experiment: {row['id']}", style="dim"), header]
    evaluations = row.get("trial_progress") or []
    visible = [item for item in evaluations if item.get("state", "running") == "running" or item.get("split") == "test"]
    if visible:
        trials = Table.grid(padding=(0, 2), expand=True)
        trials.add_column()
        trials.add_column(ratio=1, min_width=8)
        trials.add_column()
        for evaluation in visible:
            trials.add_row(
                _watch_text(_watch_candidate(evaluation)),
                ProgressBar(total=evaluation["total"], completed=evaluation["completed"]),
                _watch_text(f"{evaluation['completed']}/{evaluation['total']} trials finished"),
            )
        lines.extend(
            [_watch_text(""), trials, _watch_text(f"Harness errors: {sum(item.get('errors', 0) for item in visible)}")]
        )
    progress = row.get("progress") or {}
    if progress.get("completed") is not None and progress.get("unit") != "round":
        lines.append(_watch_text(f"Overall: {_progress(row)}", style="dim"))
    activity = row.get("recent_activity") or []
    if activity:
        lines.extend([_watch_text(""), _watch_text("Recent activity", style="bold")])
        for event in activity[-4:]:
            marker = "✓" if event["kind"] == "completed" else "!" if event["kind"] == "error" else "•"
            lines.append(_watch_text(f"{marker} {event['message']}"))
    last_trial = row.get("last_trial_finished_at")
    if visible and any(item.get("state", "running") == "running" for item in visible):
        freshness = (
            f"last trial finished {_duration(time.time() - last_trial)} ago"
            if last_trial
            else f"last progress change {_duration(unchanged)} ago"
            if any(item["completed"] for item in visible)
            else "waiting for first trial result"
        )
    else:
        freshness = f"last progress change {_duration(unchanged)} ago"
    lines.append(
        _watch_text(
            f"Elapsed {_duration(row.get('elapsed_seconds') or elapsed)} · {freshness}"
            + (" · Ctrl+C to stop watching" if active else ""),
            style="dim",
        )
    )
    return Group(*lines)


def register_commands(app: typer.Typer) -> None:
    """Expose benchmark commands under ``benchmark``."""
    benchmark = typer.Typer(help="Submit and manage Experimenter benchmark runs", no_args_is_help=True)

    @benchmark.callback()
    def load_management_environment(ctx: typer.Context) -> None:
        """Apply repository output/cache settings to management commands too."""
        # Execution commands select their own file after parsing --env-file.
        if ctx.invoked_subcommand not in {"check", "submit", "resume", "evaluate"}:
            try:
                load_environment_file(None)
            except (OSError, ValueError) as error:
                presentation().error(str(error))
                raise typer.Exit(code=1) from None

    def configure_output(
        output_root: Path = typer.Option(..., "--output-root", help="Per-user experiment output root."),
        cache_root: Path = typer.Option(..., "--cache-root", help="Shared cache root outside experiment outputs."),
    ) -> None:
        """Save the per-user output and cache roots used by benchmark runs."""
        try:
            configured_output, cache = submission_store.configure(output_root, cache_root)
            presentation().heading("Configured")
            presentation().line(f"Output root: {configured_output}")
            presentation().line(f"Cache root:  {cache}")
            presentation().hint("experimenter benchmark submit --config <file>")
        except (OSError, submission_store.SubmissionError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def submit_benchmark(
        config: Path = typer.Option(..., "--config", help="Pinned benchmark YAML contract."),
        env_file: Path | None = typer.Option(
            None, "--env-file", help="Override the repository .env file; file values override shell variables."
        ),
        reuse_baseline_from: Path | None = typer.Option(
            None,
            "--reuse-baseline-from",
            help="Reuse a compatible baseline. Optimizer families share completed validation and held-out evidence.",
        ),
    ) -> None:
        """Start a benchmark in the background and return its run ID."""
        try:
            run_id = submission_store.submit(
                config,
                env_file=env_file,
                reuse_baseline_from=reuse_baseline_from,
            )
            presentation().scalar(run_id)
            presentation().hint(command("experimenter", "benchmark", "watch", run_id))
        except (OSError, ValueError, yaml.YAMLError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def resume_benchmark(
        run_id: str,
        env_file: Path | None = typer.Option(
            None, "--env-file", help="Override the repository .env file; file values override shell variables."
        ),
    ) -> None:
        """Continue an inactive submission from its saved benchmark contract."""
        try:
            submission_store.resume(run_id, env_file=env_file)
            presentation().scalar(run_id)
            presentation().hint(command("experimenter", "benchmark", "watch", run_id))
        except (OSError, submission_store.SubmissionError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def cancel_benchmark(
        run_id: str,
        remove_sandbox: bool = typer.Option(False, "--remove-sandbox", help="Delete the active OpenShell sandbox."),
    ) -> None:
        """Request cancellation of an active submission."""
        try:
            submission_store.cancel(run_id, remove_sandbox=remove_sandbox)
            presentation().scalar(run_id)
            removal = "removal requested" if remove_sandbox else "preserved"
            presentation().receipt(f"Cancellation requested; sandbox {removal}.")
            presentation().hint(command("experimenter", "benchmark", "status", run_id))
        except (OSError, submission_store.SubmissionError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    for name, callback in (
        ("configure", configure_output),
        ("submit", submit_benchmark),
        ("resume", resume_benchmark),
        ("cancel", cancel_benchmark),
    ):
        benchmark.command(name, cls=PresentationCommand)(callback)

    def list_submissions() -> None:
        """List every benchmark submitted under the configured output root."""
        try:
            rows = overview.list_runs()
        except (OSError, ValueError, yaml.YAMLError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None
        if presentation().json:
            presentation().result(rows)
            return
        if not rows:
            presentation().line("No submitted Experimenter runs were found.")
            presentation().hint("experimenter benchmark submit --config <file>")
            return
        columns = ["Run ID", "State", "Profile", "Progress", "Phase"]
        table_rows = [
            [
                row.get("id"),
                presentation().state(row.get("state")),
                row.get("profile"),
                _progress(row),
                row.get("phase"),
            ]
            for row in rows
        ]
        if presentation().options.verbose:
            columns.extend(["Winner", "Created"])
            for values, row in zip(table_rows, rows, strict=True):
                values.extend([row.get("winner"), row.get("created_at")])
        presentation().table(
            f"Benchmark runs  {len(rows)}",
            table_rows,
            columns=columns,
            hints=["experimenter benchmark status <run-id>"],
        )

    def submission_status(run_id: str) -> None:
        """Show the latest benchmark phase, progress, and result."""
        try:
            row = overview.status(run_id)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None
        if presentation().json:
            presentation().result(row)
            return
        state = presentation().value(row.get("state"))
        presentation().table(
            f"Run {run_id}  {state.upper()}",
            [
                ("State", presentation().state(state)),
                ("Profile", row.get("profile")),
                ("Phase", row.get("phase")),
                ("Progress", _progress(row)),
                ("Attempt", row.get("attempt")),
                ("Created", row.get("created_at")),
                *([("Winner", row["winner"])] if row.get("winner") else []),
                *([("Error", row["error"])] if row.get("error") else []),
                ("Log", row.get("log")),
                ("Artifacts", row.get("artifacts")),
            ],
            style="red" if state in {"failed", "invalid"} else "green" if state == "completed" else "blue",
        )
        if state in {"failed", "invalid"}:
            presentation().warning("The run did not complete. Inspect the error and attempt log above.")
            presentation().hint(command("experimenter", "benchmark", "artifacts", run_id))
        elif row.get("error"):
            presentation().warning("The run reported an error. Inspect its attempt log for details.")
        if state == "interrupted":
            presentation().hint(command("experimenter", "benchmark", "resume", run_id))
        elif state == "completed":
            presentation().hint(command("experimenter", "benchmark", "evaluations", run_id))
        elif state in {"running", "submitted", "cancelling"}:
            presentation().hint(command("experimenter", "benchmark", "watch", run_id))

    def watch_submission(run_id: str) -> None:
        """Follow a submitted run until it reaches a terminal state."""
        display = presentation()
        started = changed_at = last_printed = time.monotonic()
        previous: str | None = None
        previous_phase: str | None = None
        history: list[dict[str, str]] = []
        seen_activity: set[str] = set()
        spinner = Spinner("dots")
        live_display = (
            Live(
                console=display.stderr,
                refresh_per_second=8,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            if display.animate
            else nullcontext()
        )
        try:
            with live_display as live:
                while True:
                    try:
                        row = overview.status(run_id)
                    except (OSError, ValueError) as error:
                        if live is not None:
                            live.stop()
                        display.error(str(error))
                        raise typer.Exit(code=1) from None
                    now = time.monotonic()
                    current = _watch_summary(row)
                    new_activity = []
                    for event in row.get("recent_activity") or []:
                        if event["id"] not in seen_activity:
                            new_activity.append(event)
                        _remember_activity(history, seen_activity, event)
                    phase = _watch_phase(row)
                    if previous_phase is not None and phase != previous_phase and row["state"] == "running":
                        event = {"id": f"phase:{previous_phase}", "message": previous_phase, "kind": "phase"}
                        if event["id"] not in seen_activity:
                            new_activity.append(event)
                        _remember_activity(history, seen_activity, event)
                    previous_phase = phase
                    row = {**row, "recent_activity": list(history)}
                    if current != previous:
                        changed_at = now
                    if live is not None:
                        live.update(_watch_render(row, spinner, now - started, now - changed_at))
                    elif not display.options.quiet and (current != previous or now - last_printed >= 30):
                        display.line(
                            f"[{int(now - started)}s] {current.replace(' · ', ' | ')} | last progress change {int(now - changed_at)}s ago",
                            err=True,
                        )
                        last_printed = now
                    if live is None and not display.options.quiet:
                        for event in new_activity:
                            display.line(f"  Activity: {event['message']}", err=True)
                    previous = current
                    if row["state"] in {"completed", "failed", "cancelled", "interrupted", "invalid"}:
                        break
                    time.sleep(2)
        except KeyboardInterrupt:
            display.receipt("Stopped watching; the run continues.")
            raise typer.Exit(130) from None
        display.table(
            f"Run {run_id}  {str(row['state']).upper()}",
            [
                ("Phase", _watch_phase(row)),
                ("Progress", _progress(row)),
                ("Elapsed", _duration(row.get("elapsed_seconds") or now - started)),
                *([("Winner", row["winner"])] if row.get("winner") else []),
                *([("Artifacts", row["artifacts"])] if row.get("artifacts") else []),
            ],
        )
        if history:
            display.heading("Recent activity")
            for event in history:
                label = (
                    "Error" if event["kind"] == "error" else "Completed" if event["kind"] == "completed" else "Phase"
                )
                display.line(f"  {label}: {event['message']}")
        if row.get("error"):
            display.error(str(row["error"]))
        next_command = (
            "evaluations" if row["state"] == "completed" else "resume" if row["state"] == "interrupted" else "status"
        )
        display.hint(command("experimenter", "benchmark", next_command, run_id))
        if row["state"] != "completed":
            raise typer.Exit(code=1)

    def list_evaluations(
        run_id: str,
        tasks: bool = typer.Option(False, "--tasks", help="Show each task's trial count and mean reward."),
    ) -> None:
        """Show candidate evaluations and their saved task results."""
        try:
            rows = overview.evaluations(run_id)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None
        if presentation().json:
            presentation().result(rows)
            return
        if not rows:
            presentation().warning(
                f"No saved evaluations for {run_id}.",
                hint="The run may still be preparing; check experimenter benchmark status.",
            )
            return
        presentation().table(
            f"Evaluations · {run_id}",
            [
                (
                    row.get("iteration"),
                    row.get("evaluation"),
                    row.get("candidate"),
                    presentation().state(row.get("state")),
                    f"{row['completed']}/{row['total'] if row['total'] is not None else '?'}",
                    f"{row['reward']:.3f}" if row.get("reward") is not None else "-",
                )
                for row in rows
            ],
            columns=("Iteration", "Evaluation", "Candidate", "State", "Trials", "Reward"),
        )
        if tasks:
            for row in rows:
                presentation().table(
                    f"Tasks · {row.get('evaluation')}",
                    [
                        (
                            task.get("task_id"),
                            f"{task['completed']}/{task['total'] if task['total'] is not None else '?'}",
                            presentation().state(task.get("state")),
                            f"{task['reward']:.3f}" if task.get("reward") is not None else "-",
                        )
                        for task in row.get("tasks") or []
                    ],
                    columns=("Task", "Trials", "State", "Reward"),
                )
        else:
            presentation().hint(command("experimenter", "benchmark", "evaluations", run_id, "--tasks"))
        failures = sum(row.get("errors", 0) for row in rows)
        pending = sum(max(0, row["total"] - row["completed"]) for row in rows if row["total"] is not None)
        unknown = any(row["total"] is None for row in rows)
        if unknown:
            presentation().warning("Expected trial counts are unknown for older evaluation artifacts.")
        if failures or pending:
            presentation().warning(
                f"{failures} harness errors and {pending} pending trial result(s)"
                + (" among evaluations with known counts." if unknown else "."),
                hint="Review the task rows above and inspect run artifacts." if tasks else "Use --tasks for details.",
            )

    def list_submission_artifacts(
        run_id: str,
        prefix: str = typer.Option("", "--prefix", help="Show only paths beginning with this prefix."),
        limit: int = typer.Option(200, "--limit", min=1),
    ) -> None:
        """List paths available from a submitted benchmark run."""
        try:
            names = overview.artifacts(run_id, prefix=prefix, limit=limit)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None
        if presentation().json:
            warnings = [f"Results may be limited to {limit}; narrow --prefix."] if len(names) == limit else []
            presentation().result(names, warnings=warnings)
            return
        for name in names:
            presentation().scalar(name)
        if not names:
            presentation().warning(
                f"No artifacts matched {prefix or 'this run'}.",
                hint="Check experimenter benchmark status or use a broader --prefix.",
            )
        else:
            message = f"Showing {len(names)} artifact path(s) for {run_id}."
            if len(names) == limit:
                message += f" Results may be limited to {limit}; narrow --prefix to see others."
            presentation().receipt(message)
            presentation().hint(
                command("experimenter", "benchmark", "download", run_id) + " <artifact> <destination>",
            )

    def download_submission_artifact(run_id: str, artifact: str, destination: Path) -> None:
        """Copy one run artifact to a new local path."""
        try:
            saved = overview.download(run_id, artifact, destination)
            presentation().scalar(saved)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def evaluate_agent(
        agent: str,
        rerun: bool = typer.Option(False, "--rerun", help="Preserve the previous attempt and rerun the full split."),
        split: str = typer.Option(..., "--split", help="Configured train, validation, or test split."),
        experiment: str = typer.Option(..., "--experiment", help="Submitted run ID or legacy output directory."),
        config: Path | None = typer.Option(
            None, "--config", help="Original benchmark YAML for a legacy output directory."
        ),
        env_file: Path | None = typer.Option(
            None, "--env-file", help="Override the repository .env file; file values override shell variables."
        ),
    ) -> None:
        """Evaluate a baseline or saved agent on one split, including during a run."""
        try:
            path = asyncio.run(
                manage.evaluate(
                    agent, split=split, experiment=experiment, config_path=config, env_file=env_file, rerun=rerun
                )
            )
            presentation().scalar(path)
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                presentation().warning(f"Could not read evaluation summary at {path}: {exc}")
                return
            if not isinstance(summary, dict):
                presentation().warning(f"Evaluation summary at {path} is not a JSON object.")
                return
            tokens = summary.get("tokens") or {}
            elapsed = summary.get("elapsed_seconds")
            presentation().table(
                "Split evaluation  "
                + ("PARTIAL" if summary.get("missing_trials") or summary.get("harness_error_count") else "COMPLETED"),
                [
                    ("Experiment", summary.get("experiment")),
                    ("Agent", summary.get("agent")),
                    ("Split", summary.get("split")),
                    ("Job", summary.get("job_name")),
                    ("Trials", f"{summary.get('observed_trials', 0)}/{summary.get('expected_trials', '?')} observed"),
                    ("Missing trials", summary.get("missing_trials")),
                    ("Harness errors", summary.get("harness_error_count")),
                    ("Elapsed", f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else None),
                    (
                        "Tokens",
                        f"in {presentation().value(tokens.get('input_tokens'))} · out {presentation().value(tokens.get('output_tokens'))} · cache {presentation().value(tokens.get('cache_tokens'))}",
                    ),
                ],
                style="yellow" if summary.get("harness_error_count") else "green",
                err=True,
            )
            metrics = summary.get("aggregate_metrics") or {}
            if metrics:
                presentation().table(
                    "Aggregate metrics",
                    [(str(key), json.dumps(value, ensure_ascii=False)) for key, value in metrics.items()],
                    err=True,
                )
            coverage = summary.get("token_coverage")
            if coverage:
                presentation().table("Token coverage", [(str(key), value) for key, value in coverage.items()], err=True)
            if summary.get("missing_trials"):
                presentation().warning(
                    f"{summary['missing_trials']} expected trial(s) have no result; check the summary and trial artifacts.",
                )
            errors = summary.get("harness_errors") or []
            if errors:
                presentation().warning(f"{len(errors)} harness error(s); full details are in {path}.")
                for item in errors[:5]:
                    presentation().line(
                        f"  {presentation().value(item.get('task_id'))}: {presentation().value(item.get('error'))}",
                        err=True,
                    )
            presentation().hint(f"Inspect {path}")
        except (OSError, ValueError, yaml.YAMLError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def check_benchmark(
        config: Path = typer.Option(..., "--config", help="Prepared local benchmark YAML."),
        env_file: Path | None = typer.Option(
            None, "--env-file", help="Override the repository .env file; file values override shell variables."
        ),
        json_output: bool = typer.Option(False, "--json", help="Emit JSON instead of the human-readable summary."),
    ) -> None:
        """Check prepared inputs and prerequisites without executing tasks."""
        try:
            result = asyncio.run(check_contract(config, env_file=env_file))
            if json_output:
                typer.echo(json.dumps(result, sort_keys=True))
                return
            if presentation().json:
                presentation().result(
                    result,
                    warnings=(
                        ["Train and validation share tasks; validation is not an independent holdout."]
                        if set(result["tasks"]["train"]) & set(result["tasks"]["validation"])
                        else []
                    ),
                )
                return
            presentation().table(
                "Benchmark ready",
                [("Benchmark", result["benchmark"]), ("Profile", result["profile"]), ("Status", result["status"])],
                style="green",
            )
            tasks = result["tasks"]
            presentation().table(
                "Selected tasks",
                [
                    (
                        role.capitalize(),
                        len(tasks[role]),
                        "\n".join(tasks[role]) if presentation().options.verbose else "Use --verbose for task names",
                    )
                    for role in ("train", "validation", "test")
                ],
                columns=("Split", "Count", "Tasks"),
            )
            if set(tasks["train"]) & set(tasks["validation"]):
                presentation().warning("Train and validation share tasks; validation is not an independent holdout.")
            submit_args = ["experimenter", "benchmark", "submit", "--config", str(config)]
            if env_file is not None:
                submit_args.extend(["--env-file", str(env_file)])
            presentation().hint(command(*submit_args))
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
            if json_output:
                typer.echo(json.dumps({"status": "error", "error": str(error)}, sort_keys=True), err=True)
            else:
                presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def record_benchmark(
        experiment: str,
        config: Path | None = typer.Option(None, "--config", help="Original contract for an output directory."),
        results_dir: Path | None = typer.Option(None, "--results-dir", help="Destination for local dashboard records."),
        include_incomplete: bool = typer.Option(False, "--include-incomplete", help="Allow valid partial snapshots."),
        skip_trace_analysis: bool = typer.Option(
            False, "--skip-trace-analysis", help="Exclude an existing trace report."
        ),
        launcher: str | None = typer.Option(None, "--launcher", help="Launcher recorded for a foreground output."),
        started_at: str | None = typer.Option(None, "--started-at", help="Foreground attempt start time."),
        finished_at: str | None = typer.Option(None, "--finished-at", help="Foreground attempt finish time."),
        exit_code: int | None = typer.Option(None, "--exit-code", help="Foreground attempt exit code."),
    ) -> None:
        """Record local results without analysis, commits, or publication."""
        try:
            paths = manage.record(
                experiment,
                config_path=config,
                results_dir=results_dir,
                include_incomplete=include_incomplete,
                include_trace_analysis=not skip_trace_analysis,
                launcher=launcher,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=exit_code,
            )
            for path in paths:
                presentation().scalar(path)
            presentation().receipt(f"Recorded  {len(paths)} result(s)" if paths else "No results recorded")
        except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    def dashboard(
        output: Path = typer.Option(..., "--output", help="Destination for the static dashboard."),
        results_dir: Path = typer.Option(results.DEFAULT_RESULTS_DIR, "--results-dir"),
    ) -> None:
        """Build a local static dashboard from saved result summaries."""
        try:
            path = results.build_dashboard(results_dir, output)
            presentation().scalar(path)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    result_commands = typer.Typer(help="Validate and maintain saved result summaries.")

    @result_commands.command("validate", cls=PresentationCommand)
    def validate_results(
        results_dir: Path = typer.Option(results.DEFAULT_RESULTS_DIR, "--results-dir"),
    ) -> None:
        """Validate saved result summaries without evaluating agents."""
        try:
            records = results.load_results(results_dir)
            presentation().scalar(f"Validated {len(records)} durable result(s) under {results_dir}")
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    @result_commands.command("backfill", cls=PresentationCommand)
    def backfill_results(
        artifacts_root: Path,
        results_dir: Path = typer.Option(results.DEFAULT_RESULTS_DIR, "--results-dir"),
    ) -> None:
        """Record current-format outputs found below an artifact directory."""
        try:
            paths = results.backfill_artifacts(artifacts_root, results_dir=results_dir)
            for path in paths:
                presentation().scalar(path)
            presentation().receipt(f"Backfilled  {len(paths)} result(s)" if paths else "No results backfilled")
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    @result_commands.command("enrich-usage", cls=PresentationCommand)
    def enrich_usage(result: Path, family: Path) -> None:
        """Add usage from matching artifacts to a saved optimization result."""
        try:
            path = results.enrich_usage(result, family)
            presentation().scalar(path)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    @result_commands.command("enrich-baseline-usage", cls=PresentationCommand)
    def enrich_baseline_usage(result: Path, family: Path) -> None:
        """Add usage from hash-verified standalone baseline artifacts."""
        try:
            path = results.enrich_baseline_usage(result, family)
            presentation().scalar(path)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    @result_commands.command("restore-usage", cls=PresentationCommand)
    def restore_usage(result: Path, previous_result: Path) -> None:
        """Restore compatible usage from a previous result snapshot."""
        try:
            path = results.restore_result_usage(result, previous_result)
            presentation().scalar(path)
        except (OSError, ValueError) as error:
            presentation().error(str(error))
            raise typer.Exit(code=1) from None

    benchmark.add_typer(result_commands, name="results")
    benchmark.command("dashboard", cls=PresentationCommand)(dashboard)
    benchmark.command("check", cls=ReportCommand)(check_benchmark)
    benchmark.command("record", cls=PresentationCommand)(record_benchmark)
    benchmark.command("evaluate", cls=PresentationCommand)(evaluate_agent)

    for name, callback, command_class in (
        ("list", list_submissions, ReportCommand),
        ("status", submission_status, ReportCommand),
        ("watch", watch_submission, PresentationCommand),
        ("evaluations", list_evaluations, ReportCommand),
        ("artifacts", list_submission_artifacts, ReportCommand),
        ("download", download_submission_artifact, PresentationCommand),
    ):
        benchmark.command(name, cls=command_class)(callback)
    app.add_typer(benchmark, name="benchmark", rich_help_panel="Start")
