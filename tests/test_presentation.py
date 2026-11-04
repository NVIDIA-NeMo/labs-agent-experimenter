# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal and machine contracts shared by the public CLI commands."""

import asyncio
import io
import json
from pathlib import Path
from typing import TextIO

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from benchmarks import commands
from experimenter.presentation import Output, OutputOptions, PresentationCommand, command, output


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def app() -> typer.Typer:
    app = typer.Typer()
    commands.register_commands(app)
    return app


@pytest.fixture(autouse=True)
def terminal_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CI",
        "NO_COLOR",
        "FORCE_COLOR",
        "TTY_COMPATIBLE",
        "EXPERIMENTER_CLI_QUIET",
        "EXPERIMENTER_CLI_FORMAT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


@pytest.mark.parametrize("width", [60, 80, 120])
def test_long_values_are_complete_and_literal(width: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", str(width))
    stream = Terminal()
    display = Output(OutputOptions(color="never"), stdout=stream)
    path = "/runs/[red]/" + "long-name-" * 30
    display.table("Runs", [[path, "running"]], columns=["Run ID", "State"])
    assert path in stream.getvalue()
    assert "\x1b" not in stream.getvalue()


def test_terminal_table_and_plain_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "120")
    terminal = Terminal()
    Output(stdout=terminal).table("Runs", [["run-1", "completed"]], columns=["Run ID", "State"])
    assert "run-1" in terminal.getvalue()
    assert "Run ID:" not in terminal.getvalue()
    plain = Terminal()
    Output(OutputOptions(format="plain", color="always"), stdout=plain).table(
        "Runs", [["run-1", "completed"]], columns=["Run ID", "State"]
    )
    assert "Run ID: run-1" in plain.getvalue()
    assert "\x1b" not in plain.getvalue()


@pytest.mark.parametrize("environment", [{"NO_COLOR": "1"}, {"TERM": "dumb"}])
def test_environment_disables_color(environment: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    stream = Terminal()
    Output(stdout=stream).heading("Ready")
    assert "\x1b" not in stream.getvalue()


def test_explicit_color_can_override_no_color_without_enabling_animation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    stream = io.StringIO()
    display = Output(OutputOptions(color="always"), stdout=stream, stderr=stream)
    display.heading("Ready")
    assert "\x1b" in stream.getvalue()
    assert not display.animate


@pytest.mark.parametrize(
    "options", [OutputOptions(format="plain"), OutputOptions(no_progress=True), OutputOptions(quiet=True)]
)
def test_animation_can_be_disabled(options: OutputOptions) -> None:
    assert not Output(options, stdout=Terminal(), stderr=Terminal()).animate


def test_animation_and_hints_use_stderr_tty_and_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    display = Output(stdout=io.StringIO(), stderr=Terminal())
    assert display.animate
    display.hint("experimenter doctor")
    assert "Next:" in display.stderr.file.getvalue()
    assert not Output(stdout=Terminal(), stderr=io.StringIO()).animate
    monkeypatch.setenv("CI", "1")
    assert not display.animate


def test_human_text_strips_terminal_commands_without_interpreting_markup() -> None:
    stream = io.StringIO()
    display = Output(stdout=stream)
    display.line("[red]literal[/red]\x1b[2J\x1b]0;title\x07\r\x00")
    assert stream.getvalue() == "[red]literal[/red]\n"


def test_ascii_sink_does_not_raise_or_lose_identifiers() -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    Output(stdout=stream).line("/runs/caf\u00e9")
    stream.flush()
    assert stream.buffer.getvalue() == b"/runs/caf\\xe9\n"


def test_copyable_commands_quote_arguments() -> None:
    assert command("experimenter", "run", "--profile", "/my project/[a].yaml") == (
        "experimenter run --profile '/my project/[a].yaml'"
    )


@pytest.mark.parametrize("args", [["--json"], ["--format", "json"]])
def test_status_json_is_query_success_even_for_failed_run(
    app: typer.Typer, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    row = {"id": "run-1", "state": "failed", "error": "[red]literal\x1b[2J"}
    monkeypatch.setattr(commands.overview, "status", lambda _: row)
    result = CliRunner().invoke(app, ["benchmark", "status", "run-1", *args])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "schema_version": 1,
        "command": "benchmark.status",
        "ok": True,
        "data": row,
        "warnings": [],
        "error": None,
    }
    assert result.stderr == ""


def test_empty_json_and_error_json_are_single_documents(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands.overview, "list_runs", lambda: [])
    result = CliRunner().invoke(app, ["benchmark", "list", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["data"] == []
    assert result.stderr == ""

    def fail(_: str) -> None:
        raise ValueError("Run not found")

    monkeypatch.setattr(commands.overview, "status", fail)
    result = CliRunner().invoke(app, ["benchmark", "status", "bad", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["error"] == "Run not found"
    assert json.loads(result.stdout)["ok"] is False
    assert result.stderr == ""


def test_invocation_options_do_not_leak(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands.submission_store, "submit", lambda *args, **kwargs: "run-1")
    monkeypatch.setattr(Output, "interactive", lambda self, **kwargs: True)
    runner = CliRunner()
    quiet = runner.invoke(app, ["benchmark", "submit", "--config", "x.yaml", "--quiet"])
    normal = runner.invoke(app, ["benchmark", "submit", "--config", "x.yaml"])
    assert quiet.exit_code == normal.exit_code == 0
    assert quiet.stdout == normal.stdout == "run-1\n"
    assert quiet.stderr == ""
    assert normal.stderr == "Next: experimenter benchmark watch run-1\n"
    assert not output().options.quiet


def test_preferences_reach_threads_and_child_reporter() -> None:
    from experimenter.experimenter.reporting import RunReporter

    app = typer.Typer()

    @app.command(cls=PresentationCommand)
    def run() -> None:
        async def flow() -> None:
            def narrate() -> None:
                RunReporter().note("routine narration")

            await asyncio.to_thread(narrate)

        asyncio.run(flow())

    runner = CliRunner()
    assert runner.invoke(app, ["--quiet"]).output == ""
    assert "routine narration" in runner.invoke(app, []).output


@pytest.mark.parametrize(
    "args",
    [
        ["status", "run-1", "--json", "--format", "plain"],
        ["list", "--quiet", "--verbose"],
        ["check", "--config", "x.yaml", "--json", "--format", "json"],
    ],
)
def test_conflicting_output_options_are_usage_errors(app: typer.Typer, args: list[str]) -> None:
    assert CliRunner().invoke(app, ["benchmark", *args]).exit_code == 2


def test_plain_help_and_parser_errors(app: typer.Typer) -> None:
    runner = CliRunner()
    for args in (["status", "--format", "plain", "--help"], ["status", "--format", "plain"]):
        result = runner.invoke(app, ["benchmark", *args], color=True)
        assert "\x1b" not in result.output
        assert "╭" not in result.output
    assert result.exit_code == 2


@pytest.mark.parametrize("mode", [["--format", "plain"], ["--color", "never"]])
def test_plain_conflicting_options_have_plain_errors(app: typer.Typer, mode: list[str]) -> None:
    result = CliRunner().invoke(app, ["benchmark", "list", *mode, "--quiet", "--verbose"], color=True)
    assert result.exit_code == 2
    assert "mutually exclusive" in result.stderr
    assert "\x1b" not in result.output and "╭" not in result.output


def test_watch_progress_is_stderr_final_report_is_stdout(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = iter(
        [
            {"id": "run-1", "state": "running", "phase": "baseline"},
            {"id": "run-1", "state": "completed", "winner": "agent-1"},
        ]
    )
    monkeypatch.setattr(commands.overview, "status", lambda _: next(rows))
    monkeypatch.setattr(commands.time, "sleep", lambda _: None)
    result = CliRunner().invoke(app, ["benchmark", "watch", "run-1", "--format", "plain"])
    assert result.exit_code == 0, result.output
    assert "RUNNING" not in result.stdout
    assert "Run run-1  COMPLETED" in result.stdout
    assert "running | Baseline" in result.stderr
    assert "\x1b" not in result.output and "\r" not in result.output


@pytest.mark.parametrize("state", ["failed", "cancelled", "interrupted", "invalid"])
def test_watch_unsuccessful_terminal_states_keep_exit_one(
    app: typer.Typer, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    monkeypatch.setattr(commands.overview, "status", lambda _: {"id": "run-1", "state": state})
    result = CliRunner().invoke(app, ["benchmark", "watch", "run-1", "--quiet"])
    assert result.exit_code == 1
    assert state.upper() in result.stdout
    assert result.stderr == ""


def test_watch_ctrl_c_detaches_without_cancelling(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(_: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(commands.overview, "status", interrupted)
    monkeypatch.setattr(commands.submission_store, "cancel", lambda *args, **kwargs: pytest.fail("Cancelled run"))
    result = CliRunner().invoke(app, ["benchmark", "watch", "run-1"])
    assert result.exit_code == 130
    assert "run continues" in result.stderr


def test_watch_keeps_bounded_recent_activity_and_plain_events(
    app: typer.Typer, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        {"id": str(i), "kind": "error" if i == 3 else "completed", "message": f"trial {i} finished"} for i in range(5)
    ]
    rows = iter(
        [
            {"id": "run-1", "state": "running", "phase": "preparing", "recent_activity": events[:2]},
            {"id": "run-1", "state": "running", "phase": "round 1: building candidates", "recent_activity": events[:2]},
            {"id": "run-1", "state": "completed", "recent_activity": events},
        ]
    )
    monkeypatch.setattr(commands.overview, "status", lambda _: next(rows))
    monkeypatch.setattr(commands.time, "sleep", lambda _: None)
    result = CliRunner().invoke(app, ["benchmark", "watch", "run-1", "--format", "plain"])
    assert result.exit_code == 0, result.output
    assert result.stderr.count("Activity: trial 0 finished") == 1
    assert "Activity: Preparing experiment" in result.stderr
    history = result.stdout.split("Recent activity\n")[1].splitlines()
    assert len(history) == 4
    assert "  Error: trial 3 finished" in history
    assert "  Completed: trial 4 finished" in history


def test_live_watch_retains_activity_and_freshness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands.time, "time", lambda: 100.0)
    stream = Terminal()
    display = Output(stdout=stream, stderr=stream)
    row = {
        "id": "run-1",
        "state": "running",
        "phase": "round 1: building candidates",
        "progress": {"total": 15},
        "recent_activity": [{"id": "p1", "kind": "phase", "message": "Proposing improvements"}],
    }
    display.stdout.print(commands._watch_render(row, commands.Spinner("dots"), 803, 162))
    transcript = stream.getvalue()
    assert "Recent activity" in transcript
    assert "Proposing improvements" in transcript
    assert "13m 23s" in transcript and "2m 42s" in transcript
    assert "Ctrl+C" in transcript


def test_check_new_json_envelope_preserves_task_order(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"tasks": {"train": ["b", "a"], "validation": ["a"], "test": []}}

    async def check(*args: object, **kwargs: object) -> dict:
        return payload

    monkeypatch.setattr(commands, "check_contract", check)
    result = CliRunner().invoke(app, ["benchmark", "check", "--config", "x.yaml", "--format", "json"])
    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["data"] == payload
    assert document["warnings"]


def test_quiet_partial_evaluation_retains_warnings(
    app: typer.Typer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"missing_trials": 1, "harness_error_count": 0}))

    async def evaluate(*args: object, **kwargs: object) -> Path:
        return summary

    monkeypatch.setattr(commands.manage, "evaluate", evaluate)
    result = CliRunner().invoke(
        app, ["benchmark", "evaluate", "baseline", "--split", "validation", "--experiment", "run-1", "--quiet"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == f"{summary}\n"
    assert "1 expected trial" in result.stderr
    assert "Tokens" not in result.stderr


@pytest.mark.parametrize("action", ["submit", "resume"])
@pytest.mark.parametrize("interactive", [False, True])
def test_submission_combined_output_has_no_duplicate_receipt(
    app: typer.Typer, monkeypatch: pytest.MonkeyPatch, action: str, interactive: bool
) -> None:
    monkeypatch.setattr(commands.submission_store, "submit", lambda *args, **kwargs: "run-1")
    monkeypatch.setattr(commands.submission_store, "resume", lambda *args, **kwargs: None)
    monkeypatch.setattr(Output, "interactive", lambda self, **kwargs: interactive)
    args = ["--config", "x.yaml"] if action == "submit" else ["run-1"]
    result = CliRunner().invoke(app, ["benchmark", action, *args, "--color", "never"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "run-1\n"
    expected = "run-1\n"
    if interactive:
        expected += "Next: experimenter benchmark watch run-1\n"
    assert result.output == expected


def test_doctor_json_failure_preserves_checks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from experimenter import cli
    from experimenter.preflight import CheckResult

    check = CheckResult(name="key", group="models", status="fail", severity="required", message="Missing key")
    env_file = tmp_path / ".env"
    env_file.write_text("EXPERIMENTER_TEST_DOTENV=presentation-fixture\n")
    monkeypatch.setenv("EXPERIMENTER_TEST_DOTENV", "inherited")
    monkeypatch.setattr(cli, "repository_env_path", lambda: env_file)
    monkeypatch.setattr(cli, "discover_profile", lambda: None)
    monkeypatch.setattr(cli, "check_profile", lambda *args: [check])
    monkeypatch.setattr(cli, "check_environment", lambda **kwargs: [])
    result = CliRunner().invoke(cli.ExperimenterCLI().get_cli(), ["doctor", "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["error"]
    assert payload["data"] == [check.model_dump()]
    assert result.stderr == ""


def test_components_empty_json_is_unsuccessful() -> None:
    from experimenter.cli import ExperimenterCLI

    result = CliRunner().invoke(ExperimenterCLI().get_cli(), ["components", "--role", "nonexistent-role", "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["error"]
    assert payload["data"] == []


def test_table_heading_uses_requested_style() -> None:
    stream = Terminal()
    Output(stdout=stream).table("Failed", [("Reason", "broken")], style="red")
    assert "31m" in stream.getvalue() or ";31m" in stream.getvalue()


def test_empty_no_color_does_not_disable_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "")
    stream = Terminal()
    Output(stdout=stream).line("Failed", style="red")
    assert "\x1b[31m" in stream.getvalue()


@pytest.mark.parametrize("cli_quiet", [False, True])
def test_reporter_quiet_keeps_final_results(cli_quiet: bool) -> None:
    from experimenter.experimenter.reporting import RunReporter, Verbosity

    app = typer.Typer()

    @app.command(cls=PresentationCommand)
    def run() -> None:
        reporter = RunReporter(verbosity=Verbosity.NORMAL if cli_quiet else Verbosity.QUIET)
        reporter.run_started(run_dir=Path("/runs/demo"), agent="agent", strategy="evolutionary")
        reporter.note("routine narration")
        reporter.run_finished(winner="agent-1", scores={}, report_path=Path("/runs/report.md"))

    result = CliRunner().invoke(app, ["--quiet"] if cli_quiet else [])
    assert result.exit_code == 0, result.output
    assert result.output == "Finished  winner=agent-1\n report:  /runs/report.md\n"


@pytest.mark.parametrize("terminal", [False, True])
def test_artifact_scalar_sanitizes_only_terminal(
    app: typer.Typer, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    name = "artifact\x1b]0;hostile\x07\x1b[2J.json"
    monkeypatch.setattr(commands.overview, "artifacts", lambda *args, **kwargs: [name])
    # CliRunner captures streams; model the actual stdout device without changing ANSI stripping.
    original_console = Output._console

    def console(self: Output, stream: TextIO) -> Console:
        monkeypatch.setattr(stream, "isatty", lambda: terminal)
        return original_console(self, stream)

    monkeypatch.setattr(Output, "_console", console)
    result = CliRunner().invoke(app, ["benchmark", "artifacts", "run-1"])
    assert result.exit_code == 0, result.output
    assert result.stdout == ("artifact.json" if terminal else name) + "\n"


@pytest.mark.parametrize("mode", [["--json"], ["--format", "json"], ["--format=json"]])
@pytest.mark.parametrize("invalid", [["--bad-flag"], [], ["--quiet", "--verbose", "run-1"]])
def test_json_usage_errors_are_single_documents(app: typer.Typer, mode: list[str], invalid: list[str]) -> None:
    result = CliRunner().invoke(app, ["benchmark", "status", *invalid, *mode], color=True)
    assert result.exit_code == 2, result.output
    payload = json.loads(result.stdout)
    assert payload["command"] == "benchmark.status"
    assert payload["ok"] is False
    assert payload["error"]
    assert payload["data"] is None
    assert result.stderr == ""


@pytest.mark.parametrize(
    "args",
    [
        ["artifacts", "run-1", "--prefix", "--json", "--bad-flag"],
        ["artifacts", "run-1", "--prefix=--format=json", "--bad-flag"],
        ["status", "--", "--json", "extra"],
        ["check", "--json", "--bad-flag"],
    ],
)
def test_option_values_and_legacy_json_do_not_select_json_errors(app: typer.Typer, args: list[str]) -> None:
    result = CliRunner().invoke(app, ["benchmark", *args])
    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert "Error" in result.stderr


def test_artifact_json_preserves_terminal_controls(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    names = ["artifact\x1b]0;title\x07\x1b[2J.json"]
    monkeypatch.setattr(commands.overview, "artifacts", lambda *args, **kwargs: names)
    result = CliRunner().invoke(app, ["benchmark", "artifacts", "run-1", "--json"], color=True)
    assert result.exit_code == 0
    assert json.loads(result.stdout)["data"] == names
    assert "\x1b" not in result.stdout


def test_check_explicit_json_parser_failure_uses_envelope(app: typer.Typer) -> None:
    result = CliRunner().invoke(app, ["benchmark", "check", "--format=json"])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["ok"] is False
    assert result.stderr == ""


def test_redirected_scalar_preserves_bytes_without_forced_cli_color() -> None:
    stream = io.StringIO()
    value = "[red]artifact\x1b[2J\x1b]0;title\x07.json"
    Output(stdout=stream).scalar(value)
    assert stream.getvalue() == value + "\n"


def test_management_environment_failure_is_reported(app: typer.Typer, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: Path | None) -> None:
        raise ValueError("Repository .env is not readable UTF-8")

    monkeypatch.setattr(commands, "load_environment_file", fail)
    result = CliRunner().invoke(app, ["benchmark", "list"])
    assert result.exit_code == 1
    assert "Error: Repository .env is not readable UTF-8" in result.stderr
    assert not isinstance(result.exception, NameError)
