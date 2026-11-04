# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared terminal presentation; data and experiment state remain owned by callers."""

import json
import os
import re
import shlex
import sys
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, NoReturn, Protocol, TextIO

import click
from rich.cells import cell_len
from rich.console import Console
from rich.table import Table
from rich.text import Text
from typer.core import TyperCommand

_ESCAPES = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]")
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_STATES = {
    "completed": "green",
    "ready": "green",
    "pass": "green",
    "running": "cyan",
    "submitted": "cyan",
    "failed": "red",
    "invalid": "red",
    "fail": "red",
    "interrupted": "yellow",
    "cancelling": "yellow",
    "warn": "yellow",
}


class CheckView(Protocol):
    """Read-only presentation contract, independent of preflight implementation."""

    @property
    def status(self) -> str: ...

    @property
    def severity(self) -> str: ...

    @property
    def group(self) -> str: ...

    @property
    def message(self) -> str: ...

    @property
    def hint(self) -> str | None: ...


def literal(value: object) -> str:
    """Remove terminal commands, retaining printable user data and line breaks."""
    return _CONTROLS.sub("", _ESCAPES.sub("", str(value)))


def command(*args: object) -> str:
    """A copyable Bash invocation, including paths containing spaces or brackets."""
    return shlex.join([str(arg) for arg in args])


@dataclass(frozen=True)
class OutputOptions:
    format: str = "auto"
    color: str = "auto"
    quiet: bool = False
    verbose: bool = False
    no_progress: bool = False


class Output:
    def __init__(
        self,
        options: OutputOptions | None = None,
        *,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        name: str = "",
    ) -> None:
        self.options = options or OutputOptions(
            format=os.environ.get("EXPERIMENTER_CLI_FORMAT", "auto"),
            quiet=os.environ.get("EXPERIMENTER_CLI_QUIET") == "1",
        )
        self.name = name
        self.stdout = self._console(stdout if stdout is not None else sys.stdout)
        self.stderr = self._console(stderr if stderr is not None else sys.stderr)

    def _console(self, stream: TextIO) -> Console:
        terminal = bool(getattr(stream, "isatty", lambda: False)())
        plain = self.options.format in {"plain", "json"} or os.environ.get("TERM") in {"dumb", "unknown"}
        color = self.options.color
        force = False if plain else True if color == "always" else terminal
        no_color = color == "never" or (color == "auto" and bool(os.environ.get("NO_COLOR")))
        return Console(
            file=stream,
            highlight=False,
            markup=False,
            emoji=False,
            force_terminal=force,
            color_system=None if plain or no_color or not force else "auto",
            no_color=no_color,
            force_interactive=terminal and not plain and not os.environ.get("CI"),
        )

    @property
    def json(self) -> bool:
        return self.options.format == "json"

    def console(self, *, err: bool = False) -> Console:
        return self.stderr if err else self.stdout

    def interactive(self, *, err: bool = False) -> bool:
        stream = self.console(err=err).file
        return (
            bool(getattr(stream, "isatty", lambda: False)())
            and self.options.format == "auto"
            and os.environ.get("TERM") not in {"dumb", "unknown"}
            and not os.environ.get("CI")
            and self.console(err=err).encoding.lower().replace("-", "") == "utf8"
        )

    @property
    def animate(self) -> bool:
        return self.interactive(err=True) and not self.options.no_progress and not self.options.quiet

    def text(self, value: object, *, style: str = "", err: bool = False) -> Text:
        text = literal(value)
        encoding = self.console(err=err).encoding
        text = text.encode(encoding, errors="backslashreplace").decode(encoding)
        return Text(text, style=style)

    def line(self, value: object = "", *, style: str = "", err: bool = False) -> None:
        self.console(err=err).print(self.text(value, style=style, err=err), soft_wrap=True)

    def scalar(self, value: object) -> None:
        """Display safe terminal text, retaining exact values in redirected stdout."""
        if getattr(self.stdout.file, "isatty", lambda: False)():
            self.line(value)
        else:
            # These bytes are data, not styling: prevent Click's ANSI stripping.
            click.echo(str(value), file=self.stdout.file, color=True)

    def heading(self, title: str, *, err: bool = False) -> None:
        self.line(title, style="bold", err=err)

    def receipt(self, message: str) -> None:
        if not self.options.quiet and not self.json:
            self.line(message, err=True)

    def hint(self, message: str) -> None:
        if self.options.quiet or not self.interactive(err=True) or self.json:
            return
        self.stderr.print(self.text(f"Next: {message}", style="cyan", err=True), soft_wrap=True)

    def warning(self, message: str, *, hint: str | None = None) -> None:
        self.line(f"Warning: {message}", style="yellow", err=True)
        if hint:
            self.line(f"Fix: {hint}", err=True)

    def error(self, message: str, *, fix: str | None = None) -> None:
        if self.json:
            self.result(None, error=message)
            return
        self.line(f"Error: {message}", style="red", err=True)
        if fix:
            self.line(f"Fix: {fix}", err=True)

    def result(self, data: object, *, error: str | None = None, warnings: Sequence[str] = ()) -> None:
        payload = {
            "schema_version": 1,
            "command": self.name,
            "ok": error is None,
            "data": data,
            "warnings": list(warnings),
            "error": error,
        }
        # Never pass machine data through terminal sanitization, wrapping or Rich.
        click.echo(json.dumps(payload, ensure_ascii=True), file=self.stdout.file)

    @staticmethod
    def value(value: object) -> str:
        return "-" if value is None or value == "" else str(value)

    def state(self, value: object) -> Text:
        label = self.value(value)
        return self.text(label, style=_STATES.get(label, ""))

    def table(
        self,
        title: str,
        rows: Sequence[Sequence[object]],
        *,
        columns: Sequence[str] | None = None,
        hints: Sequence[str] = (),
        style: str = "",
        err: bool = False,
    ) -> None:
        if err and self.options.quiet:
            return
        self.line(title, style=f"bold {style}".strip(), err=err)
        rendered = [
            [
                self.text(
                    item.plain if isinstance(item, Text) else self.value(item),
                    style=str(item.style) if isinstance(item, Text) else "",
                    err=err,
                )
                for item in row
            ]
            for row in rows
        ]
        console = self.console(err=err)
        if columns:
            widths = [
                max([cell_len(label), *[max(map(cell_len, row[i].plain.splitlines() or [""])) for row in rendered]])
                for i, label in enumerate(columns)
            ]
            fits = sum(widths) + 2 * (len(columns) - 1) <= console.width
            if self.interactive(err=err) and console.width >= 80 and fits:
                table = Table(box=None, padding=(0, 1), pad_edge=False, header_style="bold")
                for column in columns:
                    table.add_column(column, no_wrap=True, overflow="fold")
                for row in rendered:
                    table.add_row(*row)
                console.print(table)
            else:
                for row in rendered:
                    for label, value in zip(columns, row, strict=True):
                        console.print(self.text(f"  {label}: ", err=err) + value, soft_wrap=True)
                    self.line(err=err)
        else:
            for row in rendered:
                console.print(self.text(f"  {row[0].plain:<12} ", err=err) + row[1], soft_wrap=True)
        for hint in hints[:1]:
            self.hint(hint)

    def checks(self, results: Sequence[CheckView], *, err: bool = False) -> None:
        failures = sum(item.status == "fail" and item.severity == "required" for item in results)
        warnings = sum(item.status == "warn" for item in results)
        self.heading(f"Environment  {'BLOCKED' if failures else 'READY'}", err=err)
        for group in sorted({item.group for item in results}):
            self.line(group.capitalize(), style="bold", err=err)
            for item in results:
                if item.group != group:
                    continue
                self.line(f"  {item.status.upper():<4}  {item.message}", style=_STATES.get(item.status, ""), err=err)
                if item.hint and item.status != "pass":
                    self.line(f"        Fix: {item.hint}", err=err)
        self.line(f"{failures} blocking failure(s), {warnings} warning(s)", err=err)


_OUTPUT: ContextVar[Output | None] = ContextVar("experimenter_output", default=None)


def output() -> Output:
    return _OUTPUT.get() or Output()


class PresentationCommand(TyperCommand):
    """Invocation-local options, propagated by asyncio.to_thread, not arbitrary threads."""

    structured = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        formats = ["auto", "plain", "json"] if self.structured else ["auto", "plain"]
        self.params.extend(
            [
                click.Option(
                    ["--format", "output_format"], type=click.Choice(formats), default="auto", help="Output format."
                ),
                click.Option(
                    ["--color"], type=click.Choice(["auto", "always", "never"]), default="auto", help="Terminal color."
                ),
                click.Option(["--quiet"], is_flag=True, help="Hide receipts and progress; retain data and warnings."),
                click.Option(["--verbose"], is_flag=True, help="Show additional metadata and task details."),
                click.Option(["--no-progress"], is_flag=True, help="Disable animated progress."),
            ]
        )
        if self.structured and not any("--json" in param.opts for param in self.params):
            self.params.append(click.Option(["--json", "output_json"], is_flag=True, help="Alias for --format json."))

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # Eager help is rendered before invoke; establish its display preference now.
        # Parsing may fail before output flags are reached. Scan known options,
        # consuming their values so option-looking filenames cannot select a mode.
        options = {
            flag: param
            for param in self.params
            if isinstance(param, click.Option)
            for flag in (*param.opts, *param.secondary_opts)
        }
        fmt, color, json_alias = "auto", "auto", False
        index = 0
        while index < len(args):
            token = args[index]
            if token == "--":
                break
            flag, equals, attached = token.partition("=")
            option = options.get(flag)
            index += 1
            if option is None:
                continue
            value = attached if equals else args[index] if index < len(args) else None
            if option.name == "output_format":
                fmt = value
            elif option.name == "color":
                color = value
            elif option.name == "output_json":
                json_alias = True
            if not option.is_flag and not option.count:
                index += max(0, option.nargs - bool(equals))
        json_mode = self.structured and (fmt == "json" or json_alias)
        ctx.meta["experimenter_json_errors"] = json_mode
        ctx.meta["experimenter_plain_help"] = fmt == "plain" or color == "never" or json_mode
        try:
            return super().parse_args(ctx, args)
        except click.ClickException as exc:
            self._usage_error(ctx, exc)

    @staticmethod
    def _usage_error(ctx: click.Context, exc: click.ClickException) -> NoReturn:
        if ctx.meta.get("experimenter_json_errors"):
            Output(OutputOptions(format="json"), name=PresentationCommand._name(ctx)).result(
                None, error=exc.format_message()
            )
            ctx.exit(exc.exit_code)
        if ctx.meta.get("experimenter_plain_help"):
            click.echo(ctx.get_usage(), err=True, color=False)
            click.echo(f"Error: {literal(exc.format_message())}", err=True, color=False)
            ctx.exit(exc.exit_code)
        raise exc

    @staticmethod
    def _name(ctx: click.Context) -> str:
        names = []
        current = ctx
        while current.parent is not None:
            names.append(current.info_name or "")
            current = current.parent
        return ".".join(reversed(names))

    def format_help(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        if ctx.meta.get("experimenter_plain_help"):
            click.Command.format_help(self, ctx, formatter)
        else:
            super().format_help(ctx, formatter)

    def invoke(self, ctx: click.Context) -> Any:
        fmt = ctx.params.pop("output_format")
        json_alias = ctx.params.pop("output_json", False)
        if json_alias:
            if fmt == "plain":
                self._usage_error(ctx, click.UsageError("--json cannot be combined with --format plain", ctx))
            fmt = "json"
        if ctx.params.get("json_output") and fmt != "auto":
            self._usage_error(
                ctx, click.UsageError("Legacy --json cannot be combined with --format; use one output mode", ctx)
            )
        opts = OutputOptions(
            fmt,
            ctx.params.pop("color"),
            ctx.params.pop("quiet"),
            ctx.params.pop("verbose"),
            ctx.params.pop("no_progress"),
        )
        if opts.quiet and opts.verbose:
            self._usage_error(ctx, click.UsageError("--quiet and --verbose are mutually exclusive", ctx))
        token = _OUTPUT.set(Output(opts, name=self._name(ctx)))
        try:
            return super().invoke(ctx)
        finally:
            _OUTPUT.reset(token)


class ReportCommand(PresentationCommand):
    structured = True
