# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Experimenter commands for dataset-driven optimization."""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import ClassVar

import typer
import yaml
from nooa import GenerationError

from experimenter.experimenter.agent import resolve_strategy_metadata
from experimenter.harbor_bridge.baseline_reuse import BASELINE_REUSE_WARNING, stage_prepared_baseline
from experimenter.openshell.launcher import (
    OpenShellLaunchError,
    OpenShellLaunchResult,
    launch_openshell_run,
    resolve_runtime_image_source,
)
from experimenter.openshell.preparation import (
    prepare_openshell_run,
    recover_completed_openshell_output,
    validate_openshell_checkpoint,
)
from experimenter.preflight import (
    CheckResult,
    Probes,
    advisories,
    check_artifacts,
    check_datasets,
    check_environment,
    check_model_connectivity,
    check_profile,
    required_failures,
)
from experimenter.presentation import PresentationCommand, ReportCommand, output
from experimenter.profile import (
    AgentProfile,
    EnvFileError,
    ProfileError,
    discover_profile,
    load_env_file,
    load_profile,
    repository_env_path,
)
from experimenter.resolve import (
    ResolveError,
    build_effective_experiment_plan,
    resolve_experiment_inputs,
)

_PREFLIGHT_PROBES: Probes | None = None  # test seam; None → real probes
_OPEN_SHELL_PREPARER = prepare_openshell_run  # test seam
_OPEN_SHELL_LAUNCHER = launch_openshell_run  # test seam


def _default_experiment_dir(profile: AgentProfile | None) -> Path:
    if profile is None:
        experiments_root = Path("tmp")
    else:
        experiments_root = profile.profile_dir / ".experimenter" / "experiments"
    experiments_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
    while True:
        candidate = experiments_root / f"{timestamp}-{uuid.uuid4().hex}"
        try:
            candidate.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return candidate


class ExperimenterCLI:
    """Build the standalone Experimenter command group."""

    name: ClassVar[str] = "experimenter"
    description: ClassVar[str] = "NeMo Agent Experimenter: optimize agents against training and validation datasets."

    def get_cli(self) -> typer.Typer:
        app = typer.Typer(
            help=self.description,
            no_args_is_help=True,
            epilog="Examples: experimenter doctor; experimenter run --profile optimizer.yaml; "
            "experimenter benchmark submit --config benchmark.yaml",
        )

        @app.callback()
        def _root() -> None:
            """Force subcommand dispatch even when only one verb is registered."""

        @app.command("run", cls=PresentationCommand, rich_help_panel="Start")
        def run(
            agent: str | None = typer.Option(
                None,
                "--agent",
                help=(
                    "Baseline agent: a local directory or a git URL with an optional ref "
                    "(e.g. ssh://git@host/group/repo.git@main). Falls back to the profile. "
                    "Git sources record baseline provenance; the winner is downloaded locally."
                ),
            ),
            ethos: str | None = typer.Option(
                None,
                "--ethos",
                help="URI of a markdown file describing the agent under test (its Ethos).",
            ),
            profile_path: Path | None = typer.Option(
                None,
                "--profile",
                help="Path to optimizer.yaml. Default: discovered by walking up from the cwd.",
                exists=True,
                dir_okay=False,
                readable=True,
            ),
            train_dataset: str | None = typer.Option(
                None,
                "--train-dataset",
                help="Train dataset: local path or harbor registry ref. Falls back to the profile.",
            ),
            validation_dataset: str | None = typer.Option(
                None,
                "--validation-dataset",
                help="Validation dataset: local path or harbor registry ref. Falls back to the profile.",
            ),
            experiment_dir: Path | None = typer.Option(
                None,
                "--experiment-dir",
                "--output",
                "--experiments-output",
                "-o",
                help=(
                    "Local experiment directory; writes eval-and-optimize/ here. "
                    "Default: <profile-dir>/.experimenter/experiments/<timestamp> "
                    "when a profile governs the run, else ./tmp."
                ),
                file_okay=False,
                dir_okay=True,
            ),
            config: Path | None = typer.Option(
                None,
                "--config",
                help="YAML or JSON configuration for the optimizer run.",
                exists=True,
                file_okay=True,
                dir_okay=False,
                readable=True,
            ),
            framework_skills: list[Path] = typer.Option(
                [],
                "--framework-skills",
                help="Path to a directory of framework skills to load into the optimizer agents. May be specified multiple times.",
                exists=True,
                file_okay=False,
                dir_okay=True,
                readable=True,
            ),
            reuse_baseline_from: Path | None = typer.Option(
                None,
                "--reuse-baseline-from",
                help="Reuse saved agent-0 train and validation results. Strongly recommended for method comparisons.",
                exists=True,
                file_okay=False,
                dir_okay=True,
            ),
        ) -> None:
            """Run offline optimization for a baseline agent (local dir or git source)."""

            _load_repository_environment()

            async def _flow() -> Callable[[], OpenShellLaunchResult] | str:
                """Resolve inputs (profile + flags) and run the Experimenter."""
                profile, profile_load_error = _load_profile_or_error(profile_path)
                config_payload = _load_config_payload(config)
                try:
                    plan = build_effective_experiment_plan(
                        profile=profile,
                        agent=agent,
                        ethos=ethos,
                        train_dataset=train_dataset,
                        validation_dataset=validation_dataset,
                        config_payload=config_payload,
                        framework_skills=framework_skills or None,
                    )
                except ResolveError as exc:
                    if profile_load_error is not None:
                        raise ResolveError(f"{profile_load_error}\n{exc}") from None
                    raise
                if profile_load_error is not None:
                    output().warning(f"Ignoring unusable optimizer.yaml: {profile_load_error}")
                if experiment_dir is not None:
                    strategy_name, _ = resolve_strategy_metadata(plan.config.strategy)
                    recovered = recover_completed_openshell_output(experiment_dir, strategy_name=strategy_name)
                    if recovered is not None:
                        return recovered.summary or ""
                if reuse_baseline_from is None:
                    output().warning(BASELINE_REUSE_WARNING)
                # Phase 1 — cheap environment checks BEFORE materialization: certain failures
                # (missing models, docker down, harbor absent) surface as the grouped
                # report before any dataset download. check_profile is
                # doctor-only on purpose: flags may fully specify the run, and resolution
                # reports missing inputs with the skeleton.
                _preflight_or_exit(
                    check_environment(
                        profile=profile,
                        probes=_PREFLIGHT_PROBES,
                    )
                )
                # Phase 2 validates effective source before
                # creating an output directory or downloading datasets.
                _preflight_or_exit(
                    check_artifacts(
                        profile,
                        agent_source=plan.agent,
                        evaluator=plan.config.outcome_evaluator_config,
                        probes=_PREFLIGHT_PROBES,
                    )
                )
                runtime_image_source = resolve_runtime_image_source()
                if experiment_dir is None:
                    experiment_dir_resolved = _default_experiment_dir(profile)
                    output().receipt(f"Experiment dir: {experiment_dir_resolved}")
                else:
                    experiment_dir_resolved = experiment_dir
                validate_openshell_checkpoint(experiment_dir_resolved, config=plan.config)
                inputs = await resolve_experiment_inputs(
                    profile=profile,
                    scratch_dir=experiment_dir_resolved / "resolved",
                    plan=plan,
                )
                prepared = await _OPEN_SHELL_PREPARER(inputs, experiment_dir=experiment_dir_resolved)
                if reuse_baseline_from is not None:
                    from benchmarks.settings import cache_root  # noqa: PLC0415
                    from benchmarks.source import baseline_registry_provenance  # noqa: PLC0415

                    provenance = await asyncio.to_thread(
                        baseline_registry_provenance, reuse_baseline_from.resolve(), cache_root()
                    )
                    stage_prepared_baseline(
                        reuse_baseline_from.resolve(),
                        prepared.root / "host/bridge/baseline-reuse",
                        sandbox_input=prepared.sandbox_input,
                        catalog_root=prepared.catalog_root,
                        agent_env=prepared.agent_env,
                        registry_provenance=provenance,
                    )
                return partial(
                    _OPEN_SHELL_LAUNCHER,
                    prepared,
                    experiment_dir=experiment_dir_resolved,
                    runtime_image_source=runtime_image_source,
                )

            try:
                launch = asyncio.run(_flow())
                # Launch on the main thread after async preparation so signals
                # reach the launcher's cleanup rather than a background thread.
                output_text = launch if isinstance(launch, str) else launch()
            except GenerationError as exc:
                # The harness raises this for a model that will not follow a return
                # contract, but also for API errors, timeouts, exhausted output
                # tokens, and unusable type annotations. Report what it said rather
                # than guessing which one it was.
                output().error(f"A model-driven step of the run failed.\n\n{exc}")
                raise typer.Exit(code=1) from None
            except (OpenShellLaunchError, LookupError, OSError, ValueError, yaml.YAMLError) as exc:
                output().error(str(exc))
                raise typer.Exit(code=1) from None
            if str(output_text):
                output().line(output_text)

        @app.command("components", cls=ReportCommand, rich_help_panel="Discover")
        def components(
            role: str | None = typer.Option(None, "--role", help="Show only this role."),
        ) -> None:
            """List the components this install can resolve by name.

            Includes anything a `pip install`ed package registered, which is how a
            developer checks their own component was picked up.
            """
            from experimenter.experimenter.registry import Component, load_plugins

            load_plugins()
            rows = sorted(Component._registry.items())
            if role is not None:
                rows = [row for row in rows if row[0][0] == role]
            records = [
                {"role": role_name, "name": name, "implementation": f"{component.__module__}.{component.__qualname__}"}
                for (role_name, name), component in rows
            ]
            if output().json:
                output().result(records, error="No components matched the selection." if not records else None)
            elif not records:
                output().line(f"No components registered{f' for role {role!r}' if role else ''}.")
            else:
                output().table(
                    f"Components  {len(records)}",
                    [[row["role"], row["name"], row["implementation"]] for row in records],
                    columns=["Role", "Name", "Implementation"],
                )
            if not records:
                raise typer.Exit(1)

        @app.command("doctor", cls=ReportCommand, rich_help_panel="Start")
        def doctor(
            profile_path: Path | None = typer.Option(None, "--profile", help="Path to optimizer.yaml."),
            check_model_connectivity_flag: bool = typer.Option(
                False,
                "--check-model-connectivity",
                help="Send a small, potentially billable request to each model connection.",
            ),
        ) -> None:
            """Diagnose the profile, agent source, datasets, direct models, and runtime."""
            _load_repository_environment()
            found = profile_path or discover_profile()
            profile_obj, profile_error = None, None
            env_results: list[CheckResult] = []
            if found is not None:
                try:
                    profile_obj = load_profile(found)
                except ProfileError as exc:
                    profile_error = str(exc)
                try:
                    _announce_env_file(found.parent)
                except EnvFileError as exc:
                    env_results.append(
                        CheckResult(
                            name="profile-env",
                            group="profile",
                            status="fail",
                            severity="required",
                            message=str(exc),
                            hint="check that .env is readable UTF-8 text",
                        )
                    )
            plan = None
            plan_results: list[CheckResult] = []
            if profile_obj is not None:
                try:
                    plan = build_effective_experiment_plan(profile=profile_obj)
                except ResolveError as exc:
                    plan_results.append(
                        CheckResult(
                            name="experiment-plan",
                            group="profile",
                            status="fail",
                            severity="required",
                            message=str(exc),
                            hint="fix optimizer.yaml or its referenced ethos/experiment_config",
                        )
                    )
            results = check_profile(profile_obj, profile_error) + env_results + plan_results
            results += check_environment(profile=profile_obj, probes=_PREFLIGHT_PROBES)
            if check_model_connectivity_flag and not any(
                result.group == "models" and result.status == "fail" for result in results
            ):
                results += asyncio.run(check_model_connectivity())
            if profile_obj is not None:
                if plan is not None:
                    results += check_artifacts(
                        profile_obj,
                        agent_source=plan.agent,
                        evaluator=plan.config.outcome_evaluator_config,
                        probes=_PREFLIGHT_PROBES,
                    )
                results += check_datasets(profile_obj)
            if output().json:
                output().result(
                    [result.model_dump() for result in results],
                    error="Required environment checks failed." if required_failures(results) else None,
                )
            else:
                output().checks(results)
            if required_failures(results):
                raise typer.Exit(code=1)

        from benchmarks.commands import register_commands  # noqa: PLC0415
        from experimenter.codex.cli import register_commands as register_codex_commands  # noqa: PLC0415

        register_commands(app)
        register_codex_commands(app)
        return app


def _load_repository_environment() -> None:
    """Load checkout settings after output options, before profile resolution."""
    try:
        loaded = load_env_file(repository_env_path(), override=True)
    except EnvFileError as exc:
        output().error(str(exc), fix="Check that .env is readable UTF-8 text")
        raise typer.Exit(code=1) from None
    if loaded:
        output().receipt(f"Loaded .env from {repository_env_path()} ({len(loaded)} vars)")


def _load_profile_or_error(profile_path: Path | None) -> tuple[AgentProfile | None, str | None]:
    """Load the explicit or discovered profile; announce a discovered one.

    Both explicit and discovered profiles must validate. A failed profile must
    not silently discard configuration, network policy, or framework skills.
    Successfully discovered profiles are echoed to stderr.
    """
    found = profile_path or discover_profile()
    if found is None:
        return None, None
    profile = load_profile(found)
    if profile_path is None:
        output().receipt(f"Using profile: {found} (agent: {profile.agent})")
    _announce_env_file(found.parent)
    return profile, None


def _announce_env_file(profile_dir: Path) -> None:
    """Load ``<profile_dir>/.env`` into the process env (set keys win) and say so."""
    env_path = profile_dir / ".env"
    loaded = load_env_file(env_path)
    if loaded:
        output().receipt(f"Loaded .env from {env_path} ({len(loaded)} vars)")


def _load_config_payload(config: Path | None) -> dict | None:
    """Read a --config file; an explicitly passed empty file is an error, not
    a silent fallback to the profile's experiment_config."""
    if config is None:
        return None
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    if payload is None:
        raise ValueError(f"--config {config} is empty; remove the flag or add settings to the file")
    return payload


def _preflight_or_exit(results: list[CheckResult]) -> None:
    """Auto-run gate: hard-error on required failures, warn on advisories."""
    if required_failures(results):
        output().checks(results, err=True)
        raise typer.Exit(code=1)
    for warning in advisories(results):
        output().warning(warning.message, hint=warning.hint)


def main() -> None:
    """Dispatch the standalone executable."""
    ExperimenterCLI().get_cli()()


if __name__ == "__main__":
    main()
