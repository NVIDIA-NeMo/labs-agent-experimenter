# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``experimenter codex prepare``: lay out one run so a user-started Codex session can drive it.

Preparation does every trusted step before the loop: it copies the agent and the
selected tasks, keeps the validation split and the agent's credentials where the
sandbox cannot read them, installs the loop skill where Codex discovers it, writes
the loop's inputs and the harness configuration, and writes Codex's configuration
with its permission profile. It starts no process: ``serve`` and ``start`` do.
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomlkit
from codex_cli_bin import bundled_codex_path

from experimenter.codex.codex_config import codex_config, sandbox_variables
from experimenter.codex.config import CodexRunConfig
from experimenter.codex.harness import HarnessConfig, SplitConfig
from experimenter.codex.layout import RunLayout
from experimenter.codex.loop import LoopSettings, LoopSettingsError, loop_settings
from experimenter.coding_agent.models import write_routed_model_catalog
from experimenter.entities import MetricTarget
from experimenter.harbor_bridge.contracts import RunProfile, standard_retry_from_config
from experimenter.materialize import copy_file, materialize_agent, materialize_dataset_selection, safe_copy_directory
from experimenter.resolve import ResolvedExperimentInputs
from experimenter.skills import skills_dir

LOOP_SKILL = "experimenter-codex"
STRATEGY = "experimenter-codex"
PREPARED_SCHEMA_VERSION = 1
SETUP_CACHE_ENV = "EXPERIMENTER_HARBOR_BRIDGE_SETUP_CACHE"
MAX_AGENT_SETUPS_ENV = "EXPERIMENTER_BRIDGE_MAX_CONCURRENT_AGENT_SETUPS"
# Live trial environments being set up at once (container start plus candidate install). Harbor's
# limit is shared by every evaluation in the harness, and 8 queued a round's 180 validation trials
# for 10-15 minutes; the shared setup cache keeps 32 installs cheap.
DEFAULT_MAX_AGENT_SETUPS = 32


class PrepareError(ValueError):
    """The run cannot be prepared as configured."""


def loop_skill_source() -> Path:
    return skills_dir() / LOOP_SKILL


def codex_install_dir() -> Path:
    """The directory bubblewrap must be able to read to start Codex's helper in the sandbox."""
    return Path(bundled_codex_path()).resolve().parents[1]


def max_agent_setups(environment: Mapping[str, str]) -> int | None:
    """The bridge's setup limit from its override variable: unset means 32, 0 means unbounded."""
    configured = environment.get(MAX_AGENT_SETUPS_ENV, "").strip()
    if not configured:
        return DEFAULT_MAX_AGENT_SETUPS
    try:
        value = int(configured)
    except ValueError:
        raise PrepareError(f"{MAX_AGENT_SETUPS_ENV} must be a non-negative integer") from None
    if value < 0:
        raise PrepareError(f"{MAX_AGENT_SETUPS_ENV} must be a non-negative integer")
    return value or None


def setup_cache(environment: Mapping[str, str]) -> Path | None:
    configured = environment.get(SETUP_CACHE_ENV, "").strip()
    if not configured:
        return None
    cache = Path(configured).expanduser().resolve()
    if cache.exists() and not cache.is_dir():
        raise PrepareError(f"{SETUP_CACHE_ENV} must name a directory")
    return cache


def run_profile(evaluator: Mapping[str, Any]) -> RunProfile:
    """Harbor's run settings from the profile's evaluator settings, by the OpenShell launcher's rules."""

    def number(key: str) -> float:
        value = evaluator.get(key)
        return 1.0 if value is None else float(value)

    attempts = evaluator.get("n_attempts", 3)
    concurrency = evaluator.get("n_concurrent_trials", os.cpu_count() or 4)
    if type(attempts) is not int or attempts < 1:
        raise PrepareError("outcome_evaluator_config.n_attempts must be a positive integer")
    if type(concurrency) is not int or concurrency < 1:
        raise PrepareError("outcome_evaluator_config.n_concurrent_trials must be a positive integer")
    retry = evaluator.get("retry", {})
    if not isinstance(retry, dict):
        raise PrepareError("outcome_evaluator_config.retry must be a mapping")
    return RunProfile(
        attempts=attempts,
        concurrency=concurrency,
        retry=standard_retry_from_config(retry),
        quiet=bool(evaluator.get("quiet", True)),
        force_build=bool(evaluator.get("force_build", True)),
        agent_timeout_multiplier=number("agent_timeout_multiplier"),
        verifier_timeout_multiplier=number("verifier_timeout_multiplier"),
        setup_timeout_multiplier=number("agent_setup_timeout_multiplier"),
        build_timeout_multiplier=number("environment_build_timeout_multiplier"),
        artifacts=tuple(evaluator.get("artifacts", [])),
    )


def agent_secrets(evaluator: Mapping[str, Any], config: CodexRunConfig, environment: Mapping[str, str]) -> dict:
    """The agent under test's environment: the profile's ``agent_env`` and the named host variables.

    All of it goes to a file only the harness reads; the sandbox and Codex's own
    environment never see it.
    """
    configured = evaluator.get("agent_env", {})
    if not isinstance(configured, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in configured.items()
    ):
        raise PrepareError("outcome_evaluator_config.agent_env must be a mapping of strings")
    missing = [name for name in config.agent_env_from_host if not environment.get(name)]
    if missing:
        raise PrepareError(
            f"agent_env_from_host variables are not set: {', '.join(missing)}. Export them or add them to .env."
        )
    return {**configured, **{name: environment[name] for name in config.agent_env_from_host}}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def write_secret(path: Path, text: str) -> None:
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text(text, encoding="utf-8")


def install_tools(layout: RunLayout) -> None:
    """Copy uv into the run: the host's copy usually sits in a home directory the sandbox cannot read."""
    uv = shutil.which("uv")
    if uv is not None:
        shutil.copy2(Path(uv).resolve(), layout.tools / "uv")


def warm_uv_cache(layout: RunLayout, project: Path) -> str | None:
    """Fill the run's uv cache from agent-0 on the trusted side, where there is network.

    Returns a warning when it fails: the loop can still edit candidates, but cannot run
    them in its own shell.
    """
    uv = layout.tools / "uv"
    if not uv.is_file():
        return "uv is not on PATH; candidates cannot be run inside the sandbox"
    staging = layout.scratch / "warm-uv-cache"
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(project, staging, ignore=shutil.ignore_patterns(".venv", "__pycache__"))
    environment = {"PATH": os.environ.get("PATH", os.defpath), **sandbox_variables(layout)}
    environment.pop("UV_OFFLINE")
    completed = subprocess.run(  # noqa: S603
        [str(uv), "sync", "--project", str(staging)], env=environment, capture_output=True, text=True, check=False
    )
    shutil.rmtree(staging, ignore_errors=True)
    if completed.returncode != 0:
        return f"warming the sandbox's uv cache failed:\n{completed.stderr[-2000:]}"
    return None


def codex_version() -> str:
    completed = subprocess.run(  # noqa: S603
        [str(bundled_codex_path()), "--version"], capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() or "unknown"


def _targets(targets: list[MetricTarget]) -> str:
    return json.dumps([target.model_dump(mode="json", exclude_none=True) for target in targets])


def _trajectory(loop: LoopSettings) -> str:
    if loop.trajectory_scorer is None:
        return "- `trajectory_scorer`: none. Skip the loop's step 7b."
    return f"- `trajectory_scorer`: `{loop.trajectory_scorer}`. `max_trajectory_tasks`: {loop.max_trajectory_tasks}."


def _limits(loop: LoopSettings) -> str:
    rounds = f"{loop.max_rounds}" if loop.max_rounds is not None else "none"
    if loop.max_candidates is None:
        return f"- `max_rounds`: {rounds}. `max_candidates`: none."
    return (
        f"- `max_rounds`: {rounds}. `max_candidates`: {loop.max_candidates} in total: successfully built candidates, "
        "the baseline and failed builds excluded, killed ones included. Each round's proposal cap comes from "
        "`candidate_budget.py` (Round step 0b)."
    )


def _progress(loop: LoopSettings) -> str:
    """NOOA reports a candidate-limited run's progress in candidates, any other in rounds."""
    if loop.max_candidates is not None:
        return f"- `progress_unit`: `candidate`. `progress_total`: {loop.max_candidates}."
    return f"- `progress_unit`: `round`. `progress_total`: {loop.max_rounds}."


def _optional(value: str | None) -> str:
    return f"`{value}`" if value is not None else "none"


def _terminator(loop: LoopSettings) -> str:
    if loop.terminator is None:
        return (
            "- `terminator`: none. Skip Round step 1: the run stops only on its limits or an empty proposal round, "
            "never on convergence or a reached objective target."
        )
    return f"- `terminator`: `{loop.terminator}` (Round step 1)."


def _train_batch(loop: LoopSettings) -> str:
    if loop.max_train_batch_tasks is None:
        return (
            "- `max_train_batch_tasks`: none. Round step 3 evaluates survivors on the full train split and reuses "
            "a cached `train` channel."
        )
    return (
        f"- `max_train_batch_tasks`: {loop.max_train_batch_tasks}. `train_batch_seed`: {loop.train_batch_seed}. "
        "Round step 3 evaluates every survivor on the round's batch from `train_batch.py`, replacing its `train` "
        "channel."
    )


def _budget(config: CodexRunConfig) -> str:
    if config.max_evaluations is None:
        return (
            "- There is no evaluation-call limit and no wall-clock limit. The run ends only through the loop itself: "
            "its round or candidate limit, the terminator deciding to stop, or an empty proposal round. Run full rounds; do not shrink a round or "
            "finalize early for budget reasons, and skip the loop's step-0 budget check.\n"
            "- `status` still reports `evaluations_used`, so the run's cost stays visible."
        )
    return (
        f"- At most {config.max_evaluations} evaluation calls in total, including baseline, train and validation. "
        "`status` reports `evaluations_used` and `max_evaluations`.\n"
        "- Before starting a round, check that the remaining calls can complete it, including validation of every "
        "candidate it builds; follow the loop's step-0 budget check."
    )


def render_loop_inputs(layout: RunLayout, loop: LoopSettings, config: CodexRunConfig, *, ethos: Path | None) -> str:
    """``loop-inputs.md``: the run-specific values the loop skill reads at Setup."""
    return f"""# Loop inputs

Written by `experimenter codex prepare`. The `experimenter-codex` skill reads this file at Setup and
copies it into `eval-and-optimize/loop-inputs.md` for every round runner. Use exactly these values.

- `run_root`: `{layout.root}`, the run directory `experimenter codex prepare` created. Commands the user runs in a host terminal take it, never `experiment_dir`; quote them to the user exactly as written here:
  - start the harness: `experimenter codex serve --run-dir {shlex.quote(str(layout.root))}`
  - finalize the run: `experimenter codex finalize --run-dir {shlex.quote(str(layout.root))}`
- `experiment_dir`: `{layout.output}`. All run state lives in `{layout.run_dir}/`.
- `candidate_root`: `{layout.agents_root}`. `{layout.agents_root}/agent-0` is already the unchanged agent under test: the baseline step records it in place and does not copy it again. Every new candidate is a sibling directory `{layout.agents_root}/agent-N`.
- `agent_source`: `{layout.agents_root}/agent-0`.
- `ethos`: {f"`{ethos}`" if ethos is not None else "none provided"}.
- `datasets.train`: `{layout.train_tasks}` (complete train tasks, readable).
- `datasets.validation`: held out. Its contents are private and are only ever scored through the harness.
- `objective_function`: `{_targets(loop.objective_function)}`. `regression_metrics`: `{_targets(loop.regression_metrics)}`.
{_limits(loop)}
{_progress(loop)}
- `max_survivors`: {loop.max_survivors}. `max_proposals`: {loop.max_proposals} per round. `min_rounds_before_stopping`: {loop.min_rounds_before_stopping}.
- Build `max_fix_attempts`: {loop.max_fix_attempts}. `max_primary_change_units`: {loop.max_primary_change_units}.
- Analysis `max_trials`: {loop.max_trials} per survivor. `max_divergent_pairs`: {loop.max_divergent_pairs}.
- `source_path`: {_optional(loop.source_path)}. `entrypoint`: {_optional(loop.entrypoint)}.
{_terminator(loop)}
{_train_batch(loop)}
{_trajectory(loop)}
- `max_concurrent_evaluations`: {config.max_concurrent_evaluations}; the harness runs at most this many at once.
- `max_concurrent_subagents`: {config.codex.max_concurrent_subagents}, the round runner included: a round runner keeps at most {max(1, config.codex.max_concurrent_subagents - 2)} of its own running and queues the rest.
- Scratch files go under `$TMPDIR` (`{layout.scratch}`) or `eval-and-optimize/analysis/scratch`; there is no writable `/tmp`.

## Budget and stopping

{_budget(config)}
- Keep `eval-and-optimize/` consistent after every step, exactly as the skill specifies, so a stopped session leaves a resumable record.
"""


def _check_new_run(root: Path) -> None:
    if (root / "prepared.json").exists():
        raise PrepareError(f"{root} is already prepared; serve and start it, or choose a new --run-dir")
    if root.exists() and any(root.iterdir()):
        raise PrepareError(f"{root} exists and is not empty; choose a new --run-dir")


async def prepare_run(
    inputs: ResolvedExperimentInputs,
    config: CodexRunConfig,
    run_root: Path,
    *,
    environment: Mapping[str, str],
    profile_path: Path | None = None,
) -> tuple[RunLayout, list[str]]:
    """Prepare ``run_root``; returns its layout and any warnings worth showing the user."""
    layout = RunLayout.at(run_root)
    _check_new_run(layout.root)
    if inputs.agent is None:
        raise PrepareError("No agent source: set agent_source in optimizer.yaml or pass --agent")
    try:
        loop, warnings = loop_settings(inputs.config)
    except LoopSettingsError as exc:
        raise PrepareError(str(exc)) from None
    evaluator = inputs.config.outcome_evaluator_config
    secrets_document = agent_secrets(evaluator, config, environment)
    provider = config.codex.provider
    if provider is not None and not environment.get(provider.api_key_env):
        raise PrepareError(f"codex.provider needs {provider.api_key_env} in the environment or .env; it is not set")
    profile = run_profile(evaluator)
    layout.create()
    work = layout.root / ".prepare"
    work.mkdir()
    try:
        await materialize_agent(
            inputs.agent,
            destination=layout.agents_root / "agent-0",
            host_work=work,
            scratch_root=work,
            clone_depth=inputs.config.source.clone_depth,
        )
        materialize_dataset_selection(inputs.train_dataset, destination=layout.train_tasks, scratch_root=work)
        materialize_dataset_selection(inputs.validation_dataset, destination=layout.validation_tasks, scratch_root=work)
        ethos = None
        if inputs.ethos is not None:
            ethos = layout.inputs / "ETHOS.md"
            copy_file(Path(inputs.ethos).expanduser(), ethos)
        shutil.copytree(
            loop_skill_source(), layout.skills / LOOP_SKILL, ignore=shutil.ignore_patterns("__pycache__", "tests.json")
        )
        for source in inputs.framework_skills_dirs:
            safe_copy_directory(source.expanduser().resolve(), layout.skills / source.name, scratch_root=work)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    layout.loop_inputs.write_text(
        render_loop_inputs(layout, loop, config, ethos=ethos),
        encoding="utf-8",
    )
    write_secret(layout.agent_secrets, json.dumps(secrets_document))
    token = secrets.token_urlsafe(32)
    write_secret(layout.harness_token, token + "\n")
    port = free_port()
    harness = HarnessConfig(
        output=layout.output,
        agents_root=layout.agents_root,
        state_root=layout.evaluator / "state",
        work_root=layout.evaluator / "work",
        splits={
            "train": SplitConfig(dataset_dir=layout.train_tasks, held_out=False),
            "validation": SplitConfig(dataset_dir=layout.validation_tasks, held_out=True),
        },
        port=port,
        token_file=layout.harness_token,
        secrets_file=layout.agent_secrets,
        allowed_hosts=list(evaluator.get("allowed_hosts", [])),
        max_concurrent_evaluations=config.max_concurrent_evaluations,
        max_evaluations=config.max_evaluations,
        profile=profile,
        setup_cache=setup_cache(environment),
        max_concurrent_agent_setups=max_agent_setups(environment),
        max_review_passes=loop.max_fix_attempts + 1,
        trace_lister=layout.skills / LOOP_SKILL / "scripts" / "trace_spans.py",
    )
    layout.harness_config.write_text(harness.model_dump_json(indent=2) + "\n", encoding="utf-8")
    model_catalog = None
    if provider is not None:
        assert config.codex.model is not None  # CodexSettings requires it with a provider
        write_secret(layout.codex_token, environment[provider.api_key_env] + "\n")
        model_catalog = write_routed_model_catalog(
            layout.codex_home, config.codex.model, supports_parallel_tool_calls=provider.supports_parallel_tool_calls
        )
    document = codex_config(
        layout,
        config.codex,
        harness_url=f"http://127.0.0.1:{port}/mcp",
        harness_token=token,
        codex_install=codex_install_dir(),
        model_catalog=model_catalog,
    )
    layout.codex_config.write_text(tomlkit.dumps(document), encoding="utf-8")
    layout.codex_config.chmod(0o600)
    install_tools(layout)
    if (warning := warm_uv_cache(layout, layout.agents_root / "agent-0")) is not None:
        warnings.append(warning)
    prepared = {
        "schema_version": PREPARED_SCHEMA_VERSION,
        "strategy": STRATEGY,
        "prepared_at": datetime.now(tz=UTC).isoformat(),
        "agent": inputs.agent,
        "profile": str(profile_path) if profile_path is not None else None,
        "codex": codex_version(),
        "python": sys.executable,
        "config": {**loop.model_dump(mode="json"), **config.model_dump(mode="json")},
        "train_tasks": sorted(path.name for path in layout.train_tasks.iterdir() if path.is_dir()),
        "validation_tasks": len([path for path in layout.validation_tasks.iterdir() if path.is_dir()]),
    }
    layout.prepared.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    return layout, warnings


def load_prepared(layout: RunLayout) -> dict[str, Any]:
    """What ``prepare`` recorded; refuses a directory it did not prepare."""
    if not layout.prepared.is_file():
        raise PrepareError(f"{layout.root} is not a prepared run; run `experimenter codex prepare` first")
    document = json.loads(layout.prepared.read_text(encoding="utf-8"))
    if document.get("schema_version") != PREPARED_SCHEMA_VERSION:
        raise PrepareError(f"{layout.prepared} has an unsupported schema version; prepare the run again")
    return document
