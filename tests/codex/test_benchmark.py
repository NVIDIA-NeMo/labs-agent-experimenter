# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark contracts can select the Experimenter Codex loop, run it unattended and read its result."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks import runner
from benchmarks.config import load_experiment_config
from experimenter.codex import launch as launch_module
from experimenter.codex.config import CodexRunConfig
from experimenter.codex.layout import RunLayout
from experimenter.codex.loop import loop_settings
from experimenter.entities import ExperimentRun
from experimenter.resolve import ResolvedExperimentInputs

ROOT = Path(__file__).parents[2]
CONTRACT = ROOT / "experiments" / "dabstep-langchain-experimenter-codex.yaml"


def _contract(tmp_path: Path, **changes: Any) -> Path:
    document = yaml.safe_load(CONTRACT.read_text())
    document["benchmark_path"] = str(ROOT / "benchmarks" / "dabstep")
    for dotted, value in changes.items():
        target = document
        *parents, leaf = dotted.split(".")
        for key in parents:
            target = target[key]
        if value is None and leaf in target:
            del target[leaf]
        else:
            target[leaf] = value
    path = tmp_path / "contract.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_the_codex_contracts_select_an_unattended_codex_loop() -> None:
    config = load_experiment_config(CONTRACT)
    assert config.improver == "experimenter-codex" and config.model_refs() is None
    assert config.codex is not None and config.codex.codex.provider is not None
    assert config.codex.codex.provider.api_key_env in config.envs_from_host


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"codex.codex.provider": None}, "unattended: set codex.codex.provider"),
        ({"codex.codex.approval_policy": "on-request"}, "approval_policy: never"),
        ({"envs_from_host": ["PATH"]}, "envs_from_host must include INFERENCE_API_KEY"),
        ({"codex": None}, "require optimizer and codex"),
        ({"profile.optimizer": None}, "require optimizer and codex"),
        ({"profile.optimizer.selector": "other"}, "selector"),
        ({"improver": "experimenter"}, "require optimizer|codex settings require improver"),
    ],
)
def test_codex_contracts_refuse_what_an_unattended_run_cannot_do(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_experiment_config(_contract(tmp_path, **{key: value for key, value in changes.items()}))


def test_codex_runs_take_their_loop_and_evaluator_settings_from_the_optimizer() -> None:
    config = load_experiment_config(CONTRACT)

    resolved = runner._resolved_optimizer_config(
        profile=config.profile,
        coding_agent=None,
        allowed_hosts=["inference.example.test"],
        agent_env={"AUT_MODEL_NAME": "m"},
    )

    evaluator = resolved.outcome_evaluator_config
    assert evaluator["n_attempts"] == config.profile.evaluation_attempts
    assert evaluator["n_concurrent_trials"] == config.profile.evaluation_concurrency
    # In-loop evaluations keep the optimizer's multiplier; the baseline and test split use the profile's.
    assert (evaluator["agent_timeout_multiplier"], config.profile.agent_timeout_multiplier) == (1.0, 3.0)
    assert evaluator["agent_env"] == {"AUT_MODEL_NAME": "m"} and "evaluation_timeout_sec" not in evaluator
    settings, warnings = loop_settings(resolved)
    assert (settings.max_rounds, settings.max_proposals, settings.max_fix_attempts) == (30, 3, 2)
    assert warnings == []


def _completed_run(run_dir: Path, *, agents: Path | None = None) -> None:
    """A finalized loop: run.json, the winner's record and its directory (inside the run unless ``agents``)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (agents or run_dir / "agents").joinpath("agent-0").mkdir(parents=True, exist_ok=True)
    run = ExperimentRun(
        id="run-1", agent="a", strategy="experimenter-codex", status="completed", winner_agent="agent-0", summary="s"
    )
    (run_dir / "run.json").write_text(run.model_dump_json())
    record = {
        "run_id": "run-1",
        "label": "agent-0",
        "generated_from": {"description": "baseline", "kind": "baseline"},
        "description": "baseline",
        "artifact": {"uri": "file:///agents/agent-0"},
    }
    (run_dir / "candidates").mkdir(exist_ok=True)
    (run_dir / "candidates" / "agent-0.json").write_text(json.dumps(record))


def test_the_runner_reads_a_published_codex_run_and_its_launch_metadata(tmp_path: Path) -> None:
    experiment = tmp_path / "experiment"
    _completed_run(experiment / "eval-and-optimize")
    metadata = launch_module.CodexLaunchMetadata(codex="codex-cli 0.144.4", model="m", endpoint="https://e/v1")
    launch_module.launch_metadata_path(experiment).parent.mkdir(parents=True)
    launch_module.launch_metadata_path(experiment).write_text(metadata.model_dump_json())

    completed = runner._completed_optimizer_result(experiment, tmp_path / "optimizer.json", "fp", "experimenter-codex")

    assert completed is not None
    summary, execution, winner, winner_dir = completed
    assert (summary, winner, execution["mode"]) == ("s", "agent-0", "codex")
    assert winner_dir == (experiment / "eval-and-optimize" / "agents" / "agent-0").resolve()
    saved = runner._OptimizerResult.model_validate_json((tmp_path / "optimizer.json").read_text())
    assert saved.execution == metadata
    with pytest.raises(ValueError, match="strategy"):
        runner._completed_optimizer_result(experiment, tmp_path / "other.json", "fp", "coding-agent-control")


async def test_launch_prepares_runs_and_publishes_and_resumes_without_preparing_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_experiment_config(CONTRACT).codex
    assert config is not None
    prepared: list[Path] = []
    driven: list[Path] = []

    async def prepare_run(inputs: Any, run_config: CodexRunConfig, root: Path, *, environment: Any) -> Any:
        layout = RunLayout.at(root)
        layout.create()
        layout.prepared.write_text("{}")
        (layout.agents_root / "agent-0").mkdir()
        prepared.append(root)
        return layout, []

    def run(layout: RunLayout, *, timeout: float | None, progress: Any) -> dict:
        driven.append(layout.root)
        _completed_run(layout.run_dir, agents=layout.agents_root)
        (layout.agents_root / "agent-0" / "main.py").write_text("print('winner')\n")
        return {"summary": "s", "winner": "agent-0"}

    monkeypatch.setattr(launch_module, "prepare_run", prepare_run)
    monkeypatch.setattr(launch_module.headless, "run", run)
    monkeypatch.setattr(launch_module, "codex_version", lambda: "codex-cli 0.144.4")
    inputs = ResolvedExperimentInputs.model_construct()
    experiment = tmp_path / "experiment"

    metadata = await launch_module.launch(inputs, config, experiment_dir=experiment, environment={}, progress=print)

    published = experiment / "eval-and-optimize"
    assert (published / "agents" / "agent-0" / "main.py").read_text() == "print('winner')\n"
    assert json.loads((published / "run.json").read_text())["winner_agent"] == "agent-0"
    assert (
        launch_module.read_launch_metadata(experiment) == metadata
        and metadata.endpoint == config.codex.provider.base_url
    )
    # An interrupted iteration resumes its prepared run; a completed loop is only finalized and republished.
    monkeypatch.setattr(launch_module, "finalize", lambda layout, allow_pending: {"summary": "again"})
    await launch_module.launch(inputs, config, experiment_dir=experiment, environment={}, progress=print)
    assert len(prepared) == 1 and len(driven) == 1
    assert json.loads((experiment / "codex-run" / "report.json").read_text()) == {"summary": "again"}


async def test_launch_refuses_a_run_nobody_can_log_in_for(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unattended"):
        await launch_module.launch(
            ResolvedExperimentInputs.model_construct(),
            CodexRunConfig(),
            experiment_dir=tmp_path,
            environment={},
        )


def test_the_langchain_contract_matches_the_reference_runs_setup() -> None:
    config = load_experiment_config(ROOT / "experiments" / "dabstep-langchain-experimenter-codex.yaml")
    reference = load_experiment_config(ROOT / "experiments" / "dabstep-experimenter.yaml")

    assert config.baselines == ["dabstep-langchain"]
    assert config.environment["AUT_MODEL_NAME"] == "nvidia/deepseek-ai/deepseek-v4-flash"
    assert "AUT_REASONING_EFFORT" not in config.environment
    assert config.profile.tasks == reference.profile.tasks
    assert (config.profile.evaluation_concurrency, config.profile.agent_timeout_multiplier) == (10, 3.0)
    assert config.profile.optimizer is not None
    loop, _ = loop_settings(config.profile.optimizer)
    assert (loop.max_rounds, loop.min_rounds_before_stopping, loop.max_survivors, loop.max_proposals) == (30, 10, 3, 3)
    assert (loop.max_fix_attempts, loop.trajectory_scorer, loop.max_trajectory_tasks) == (2, "goal-tree", 5)
    assert config.profile.optimizer.strategy == "evolutionary" and config.profile.optimizer.builder == "code-edit"
    assert config.profile.optimizer.outcome_evaluator_config["agent_timeout_multiplier"] == 1.0
