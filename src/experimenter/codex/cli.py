# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``experimenter codex``: run the Experimenter loop in a Codex session the user starts.

One run, three terminals' worth of steps the user can see:

    experimenter codex prepare --run-dir RUN      # lay out the run (once)
    experimenter codex serve --run-dir RUN        # terminal A: the trusted harness
    experimenter codex start --run-dir RUN        # terminal B: Codex; then type $experimenter-codex
    experimenter codex status --run-dir RUN       # any time
    experimenter codex finalize --run-dir RUN     # after the loop stops
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
import yaml

from experimenter.codex.config import CONFIG_FILENAME, CodexRunConfig, load_run_config
from experimenter.codex.layout import RunLayout
from experimenter.presentation import PresentationCommand, ReportCommand, command, output
from experimenter.profile import (
    AgentProfile,
    EnvFileError,
    ProfileError,
    discover_profile,
    load_env_file,
    load_profile,
    repository_env_path,
)

RUN_DIR_HELP = "The run directory `experimenter codex prepare` created."


def _load_environment(profile_dir: Path) -> None:
    """The checkout's .env overrides, the profile's .env fills in, as `experimenter run` loads them."""
    try:
        loaded = load_env_file(repository_env_path(), override=True)
        if loaded:
            output().receipt(f"Loaded .env from {repository_env_path()} ({len(loaded)} vars)")
        if loaded := load_env_file(profile_dir / ".env"):
            output().receipt(f"Loaded .env from {profile_dir / '.env'} ({len(loaded)} vars)")
    except EnvFileError as exc:
        output().error(str(exc), fix="Check that .env is readable UTF-8 text")
        raise typer.Exit(code=1) from None


def _profile(path: Path | None) -> tuple[AgentProfile, Path]:
    found = path or discover_profile()
    if found is None:
        output().error("No optimizer.yaml found", fix="Pass --profile, or run from the agent's directory")
        raise typer.Exit(code=1)
    try:
        profile = load_profile(found)
    except ProfileError as exc:
        output().error(str(exc))
        raise typer.Exit(code=1) from None
    if path is None:
        output().receipt(f"Using profile: {found} (agent: {profile.agent})")
    return profile, found.resolve()


def _default_run_dir(profile: AgentProfile) -> Path:
    stamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
    return profile.profile_dir / ".experimenter" / "codex-runs" / stamp


def _layout(run_dir: Path) -> RunLayout:
    from experimenter.codex.prepare import PrepareError, load_prepared  # noqa: PLC0415

    layout = RunLayout.at(run_dir)
    try:
        load_prepared(layout)
    except PrepareError as exc:
        output().error(str(exc))
        raise typer.Exit(code=1) from None
    return layout


def _run_status(layout: RunLayout) -> dict[str, Any]:
    from experimenter.codex.harness import EvaluationLedger, load_config, pending_work  # noqa: PLC0415
    from experimenter.codex.start import harness_problem  # noqa: PLC0415

    config = load_config(layout.harness_config)
    ledger = EvaluationLedger(config.state_root)
    loop: dict[str, Any] = {}
    run_json = layout.run_dir / "run.json"
    if run_json.is_file():
        try:
            loop = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loop = {"status": "unreadable"}
    candidates = []
    for path in sorted((layout.run_dir / "candidates").glob("agent-*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        validation = ((record.get("rewards") or {}).get("validation") or {}).get("metrics") or {}
        candidates.append({"label": record.get("label", path.stem), "validation_reward": validation.get("reward")})
    summaries = sorted((layout.run_dir / "analysis").glob("round-*-summary.md"))
    return {
        "run_dir": str(layout.root),
        "harness": harness_problem(layout) or "running",
        "loop_status": loop.get("status", "not started"),
        "stop_reason": (loop.get("runtime_metadata") or {}).get("stop_reason"),
        "winner": loop.get("winner_agent"),
        "rounds_summarized": len(summaries),
        "evaluations_used": ledger.used(),
        "max_evaluations": config.max_evaluations,
        "pending": pending_work(config),
        "candidates": candidates,
    }


def register_commands(app: typer.Typer) -> None:
    """Expose the Codex path under ``codex``."""
    codex = typer.Typer(
        help="Run the Experimenter loop in your own Codex session (prepare, serve, start, status, finalize).",
        no_args_is_help=True,
    )

    @codex.command("doctor", cls=ReportCommand)
    def doctor(
        profile_path: Path | None = typer.Option(None, "--profile", help="Path to optimizer.yaml.", dir_okay=False),
        run_dir: Path | None = typer.Option(None, "--run-dir", help="Also check a prepared run: login and harness."),
    ) -> None:
        """Check Docker, Harbor, the profile, Codex and, with --run-dir, the run's login and harness."""
        from experimenter.codex.prepare import codex_version  # noqa: PLC0415
        from experimenter.codex.start import harness_problem, login_problem  # noqa: PLC0415
        from experimenter.preflight import (  # noqa: PLC0415
            CheckResult,
            Probes,
            check_artifacts,
            check_datasets,
            check_profile,
            make_check_result,
            required_failures,
        )

        results: list[CheckResult] = []
        profile: AgentProfile | None = None
        error: str | None = None
        found = profile_path or discover_profile()
        if found is not None:
            try:
                profile = load_profile(found)
            except ProfileError as exc:
                error = str(exc)
        results += check_profile(profile, error)
        code, _ = Probes().run_cmd(["docker", "info"])
        results.append(
            make_check_result(
                "docker", "runtime", code == 0, "required", "docker daemon running", "docker daemon not running",
                hint="start Docker; Harbor evaluation requires it",
            )
        )  # fmt: skip
        version = codex_version()
        results.append(
            make_check_result(
                "codex", "codex", version != "unknown", "required", f"bundled {version}", "bundled Codex did not run",
                hint="uv sync --frozen",
            )
        )  # fmt: skip
        if profile is not None:
            results += check_artifacts(profile)
            results += check_datasets(profile)
        if run_dir is not None:
            layout = _layout(run_dir)
            login = login_problem(layout)
            results.append(
                make_check_result("codex-login", "run", login is None, "required", "Codex is logged in", login or "")
            )
            harness = harness_problem(layout)
            results.append(
                make_check_result(
                    "harness", "run", harness is None, "required", "harness answers with the run's token", harness or "",
                )
            )  # fmt: skip
        if output().json:
            output().result(
                [result.model_dump() for result in results],
                error="Required checks failed." if required_failures(results) else None,
            )
        else:
            output().checks(results)
        if required_failures(results):
            raise typer.Exit(code=1)

    @codex.command("prepare", cls=PresentationCommand)
    def prepare(
        profile_path: Path | None = typer.Option(None, "--profile", help="Path to optimizer.yaml.", dir_okay=False),
        config: Path | None = typer.Option(
            None,
            "--config",
            help="The loop's run config, as for `experimenter run`; default: the profile's experiment_config.",
            exists=True,
            dir_okay=False,
        ),
        codex_config: Path | None = typer.Option(
            None,
            "--codex-config",
            help="Harness and Codex settings, instead of the profile's `codex:` section.",
            dir_okay=False,
        ),
        run_dir: Path | None = typer.Option(
            None, "--run-dir", help="New run directory. Default: <profile-dir>/.experimenter/codex-runs/<timestamp>."
        ),
    ) -> None:
        """Lay out a run: agent, tasks, held-out split, skills, harness and Codex configuration."""
        from experimenter.codex.prepare import PrepareError, prepare_run  # noqa: PLC0415
        from experimenter.resolve import ResolveError, resolve_experiment_inputs  # noqa: PLC0415

        profile, found = _profile(profile_path)
        _load_environment(profile.profile_dir)
        try:
            run_config = load_run_config(codex_config) if codex_config else _profile_codex(profile, found)
            config_payload = _config_payload(config)
            root = (run_dir or _default_run_dir(profile)).expanduser().resolve()

            async def flow() -> tuple[RunLayout, list[str]]:
                inputs = await resolve_experiment_inputs(
                    profile=profile, scratch_dir=root / ".prepare", config_payload=config_payload
                )
                return await prepare_run(
                    inputs,
                    run_config,
                    root,
                    environment=dict(os.environ),
                    profile_path=found,
                )

            layout, warnings = asyncio.run(flow())
        except (PrepareError, ResolveError, OSError, ValueError, yaml.YAMLError) as exc:
            output().error(str(exc))
            raise typer.Exit(code=1) from None
        for warning in warnings:
            output().warning(warning)
        run = str(layout.root)
        output().heading("Prepared")
        output().line(f"Run directory: {layout.root}")
        output().line("Next, in this order, each in a terminal with the Experimenter's environment active")
        output().line(f"(`{_activate_command()}`, or prefix the commands with `uv run` in its checkout):")
        steps = [
            f"Terminal A, the harness:          {command('experimenter', 'codex', 'serve', '--run-dir', run)}",
            f"Terminal B, Codex:                {command('experimenter', 'codex', 'start', '--run-dir', run)}",
        ]
        if run_config.codex.provider is None:
            steps.insert(0, f"Log Codex in for this run (once): {_login_command(layout)}")
        else:
            output().receipt(f"Codex uses {run_config.codex.provider.base_url}; no login needed")
        for number, step in enumerate(steps, start=1):
            output().line(f"  {number}. {step}")
        output().line("     then type $experimenter-codex in the Codex session.")

    @codex.command("serve", cls=PresentationCommand)
    def serve(run_dir: Path = typer.Option(..., "--run-dir", help=RUN_DIR_HELP)) -> None:
        """Run the trusted harness in the foreground; Ctrl-C stops it and removes its task containers."""
        from experimenter.codex import harness  # noqa: PLC0415
        from experimenter.codex.codex_config import set_harness_url  # noqa: PLC0415
        from experimenter.codex.prepare import load_prepared  # noqa: PLC0415

        layout = _layout(run_dir)
        # The agent's credentials reach its trials from this process's environment, as they do from the
        # standard loop's bridge: load the .env files `prepare` read. A run prepared without a profile (a
        # benchmark's) keeps the environment its driver gave it.
        if profile := load_prepared(layout).get("profile"):
            _load_environment(Path(profile).parent)
        config = harness.load_config(layout.harness_config)
        try:
            listener = harness.bind(config.port)
        except OSError:
            listener = harness.bind(0)
            config = config.model_copy(update={"port": listener.getsockname()[1]})
            layout.harness_config.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
            set_harness_url(layout.codex_config, f"http://127.0.0.1:{config.port}/mcp")
            output().warning(
                f"The run's port was taken; the harness now uses {config.port}. Restart any Codex session of this run."
            )
        cancelled = harness.EvaluationLedger(config.state_root).cancel_running()
        if cancelled:
            output().warning(f"Marked evaluations {cancelled} cancelled: an earlier harness stopped while they ran.")
        removed = harness.sweep_leftover_shells(harness.task_roots(config))
        if removed:
            output().receipt(f"Removed {len(removed)} task containers an earlier harness left behind")
        harness.LOG_FILE = layout.harness_log
        # One line per evaluation, review and shell; the MCP library's per-request INFO lines drown them.
        logging.getLogger("mcp").setLevel(logging.WARNING)
        harness.log(f"harness for {layout.root} listening on 127.0.0.1:{config.port}; Ctrl-C stops it")
        asyncio.run(harness.serve(config, listener))

    @codex.command("start", cls=PresentationCommand)
    def start(
        run_dir: Path = typer.Option(..., "--run-dir", help=RUN_DIR_HELP),
        print_only: bool = typer.Option(False, "--print", help="Print the launch command instead of running it."),
        resume: bool = typer.Option(False, "--resume", help="Resume the run's most recent Codex session."),
    ) -> None:
        """Open the run's Codex session in this terminal: a clean environment, the run's CODEX_HOME and sandbox."""
        from experimenter.codex.start import (  # noqa: PLC0415
            exec_session,
            harness_problem,
            login_problem,
            printable_command,
            session_command,
            session_environment,
        )

        layout = _layout(run_dir)
        environment = session_environment(layout, os.environ)
        launch = session_command(resume=resume)
        if print_only:
            output().line(printable_command(layout, environment, launch))
            return
        for problem in (harness_problem(layout), login_problem(layout)):
            if problem is not None:
                output().error(problem)
                raise typer.Exit(code=1)
        output().receipt("Starting Codex. Check `/status` shows `Profile experimenter`, then type $experimenter-codex.")
        exec_session(layout, launch, environment)

    @codex.command("run", cls=ReportCommand)
    def run_unattended(
        run_dir: Path = typer.Option(..., "--run-dir", help=RUN_DIR_HELP),
        timeout_hours: float | None = typer.Option(
            None, "--timeout-hours", min=0.01, help="Stop Codex after this long; unset lets the loop end itself."
        ),
    ) -> None:
        """Drive the run without a person (benchmarks, CI): harness, Codex app-server, loop, finalize."""
        from experimenter.codex.headless import HeadlessError  # noqa: PLC0415
        from experimenter.codex.headless import run as run_headless  # noqa: PLC0415
        from experimenter.codex.prepare import PrepareError  # noqa: PLC0415

        layout = _layout(run_dir)
        try:
            report = run_headless(
                layout,
                timeout=None if timeout_hours is None else timeout_hours * 3600,
                progress=output().receipt,
            )
        except (HeadlessError, PrepareError, OSError) as exc:
            output().error(str(exc))
            raise typer.Exit(code=1) from None
        if output().json:
            output().result(report)
            return
        output().heading("Finished")
        output().line(f"Goal: {report['goal_status']}")
        output().line(report["summary"])
        output().line(f"Winner: {report['winner_path']}")

    @codex.command("status", cls=ReportCommand)
    def status(run_dir: Path = typer.Option(..., "--run-dir", help=RUN_DIR_HELP)) -> None:
        """Show the loop's progress, the harness's evaluations and the candidates so far."""
        report = _run_status(_layout(run_dir))
        if output().json:
            output().result(report)
            return
        output().heading("Experimenter Codex run")
        for key in ("run_dir", "harness", "loop_status", "stop_reason", "winner", "rounds_summarized"):
            if report[key] is not None:
                output().line(f"{key.replace('_', ' ').capitalize()}: {report[key]}")
        limit = report["max_evaluations"]
        output().line(f"Evaluations used: {report['evaluations_used']}" + (f" of {limit}" if limit else ""))
        for item in report["pending"]:
            output().line(f"Running: {item}")
        for candidate in report["candidates"]:
            reward = candidate["validation_reward"]
            output().line(f"  {candidate['label']}: validation reward {'-' if reward is None else reward}")

    @codex.command("finalize", cls=ReportCommand)
    def finalize(run_dir: Path = typer.Option(..., "--run-dir", help=RUN_DIR_HELP)) -> None:
        """Write the final records, pick the winner if the loop did not, and audit the session."""
        from experimenter.codex.finalize import finalize as finalize_run  # noqa: PLC0415

        try:
            report = finalize_run(_layout(run_dir))
        except (OSError, RuntimeError, ValueError) as exc:
            output().error(str(exc))
            raise typer.Exit(code=1) from None
        if output().json:
            output().result(report)
            return
        output().heading("Finalized")
        output().line(report["summary"])
        output().line(f"Winner: {report['winner_path']}")
        output().line(f"Audit:  {report['audit']}")

    app.add_typer(codex, name="codex", rich_help_panel="Start")


def _config_payload(config: Path | None) -> Any | None:
    """Read ``--config`` as ``experimenter run`` does: an empty file is an error, not the profile's config."""
    if config is None:
        return None
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    if payload is None:
        raise ValueError(f"--config {config} is empty; remove the flag or add settings to the file")
    return payload


def _profile_codex(profile: AgentProfile, found: Path) -> CodexRunConfig:
    """The profile's ``codex:`` section; a ``codex.yaml`` left beside it is refused, not ignored."""
    stale = profile.profile_dir / CONFIG_FILENAME
    if stale.is_file():
        raise ValueError(
            f"{stale} is no longer read: move its settings under `codex:` in {found}, or pass --codex-config {stale}"
        )
    return profile.codex or CodexRunConfig()


def _activate_command() -> str:
    """How to make ``experimenter`` callable in a new terminal: activate the environment running it."""
    return f"source {shlex.quote(str(Path(sys.prefix) / 'bin' / 'activate'))}"


def _login_command(layout: RunLayout) -> str:
    from experimenter.codex.start import codex_binary  # noqa: PLC0415

    return f"CODEX_HOME={shlex.quote(str(layout.codex_home))} {shlex.quote(str(codex_binary()))} login"
