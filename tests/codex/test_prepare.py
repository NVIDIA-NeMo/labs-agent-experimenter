# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation lays a run out so the sandbox reads train tasks and skills, never held-out data or secrets."""

from __future__ import annotations

import json
import shlex
import stat
from pathlib import Path

import pytest
import tomlkit

from experimenter.codex import prepare as prepare_module
from experimenter.codex import start
from experimenter.codex.codex_config import codex_config
from experimenter.codex.config import CodexProvider, CodexRunConfig, CodexSettings, load_run_config
from experimenter.codex.harness import HarnessConfig
from experimenter.codex.layout import RunLayout
from experimenter.codex.loop import loop_settings
from experimenter.config import AgentSourceConfig, EvolutionaryOptimizerConfig
from experimenter.entities import DatasetRef
from experimenter.resolve import ResolvedExperimentInputs


def _task_dataset(path: Path, *names: str) -> Path:
    for name in names:
        task = path / name
        (task / "environment").mkdir(parents=True)
        (task / "tests").mkdir()
        (task / "task.toml").write_text(
            f'[task]\nname = "fixture/{name}"\n[environment]\ntype = "docker"\n[verifier]\n', encoding="utf-8"
        )
        (task / "instruction.md").write_text("trusted\n", encoding="utf-8")
        (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
        (task / "tests" / "test.sh").write_text("expected_answer=NL\n", encoding="utf-8")
    return path


def _inputs(tmp_path: Path, config: EvolutionaryOptimizerConfig | None = None) -> ResolvedExperimentInputs:
    agent = tmp_path / "agent"
    agent.mkdir(parents=True)
    (agent / "main.py").write_text("print('agent')\n", encoding="utf-8")
    ethos = tmp_path / "ETHOS.md"
    ethos.write_text("# Ethos\n", encoding="utf-8")
    skills = tmp_path / "langchain-framework"
    skills.mkdir()
    (skills / "SKILL.md").write_text("# Framework\n", encoding="utf-8")
    config = config or EvolutionaryOptimizerConfig()
    config.outcome_evaluator_config = {
        "allowed_hosts": ["inference.example.com"],
        "n_attempts": 1,
        "n_concurrent_trials": 4,
        "agent_env": {"AUT_MODEL_NAME": "example/model"},
    }
    return ResolvedExperimentInputs(
        agent=str(agent),
        ethos=str(ethos),
        train_dataset=DatasetRef(uri=str(_task_dataset(tmp_path / "train", "t1", "t2")), metadata={"id": "train"}),
        validation_dataset=DatasetRef(uri=str(_task_dataset(tmp_path / "validation", "v1")), metadata={"id": "v"}),
        config=config,
        framework_skills_dirs=[skills],
    )


@pytest.fixture
def no_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preparation copies uv and warms its cache with a real `uv sync`; tests skip both."""
    monkeypatch.setattr(prepare_module, "install_tools", lambda layout: None)
    monkeypatch.setattr(prepare_module, "warm_uv_cache", lambda layout, project: None)


async def _prepared(
    tmp_path: Path, config: CodexRunConfig | None = None, run_config: EvolutionaryOptimizerConfig | None = None
) -> RunLayout:
    layout, warnings = await prepare_module.prepare_run(
        _inputs(tmp_path, run_config),
        config or CodexRunConfig(agent_env_from_host=["INFERENCE_API_KEY"]),
        tmp_path / "run",
        environment={"INFERENCE_API_KEY": "sk-host", "UNRELATED_SECRET": "nope"},
    )
    assert warnings == []
    return layout


async def test_prepare_lays_out_the_run(tmp_path: Path, no_uv: None) -> None:
    layout = await _prepared(tmp_path)

    assert (layout.agents_root / "agent-0" / "main.py").is_file()
    assert sorted(path.name for path in layout.train_tasks.iterdir()) == ["t1", "t2"]
    assert sorted(path.name for path in layout.validation_tasks.iterdir()) == ["v1"]
    assert (layout.inputs / "ETHOS.md").read_text() == "# Ethos\n"
    skill = layout.skills / "experimenter-codex"
    assert (skill / "SKILL.md").is_file() and (skill / "scripts" / "state_io.py").is_file()
    assert not (skill / "tests.json").exists()
    assert (layout.skills / "langchain-framework" / "SKILL.md").is_file()
    assert not (layout.root / ".prepare").exists()
    prepared = prepare_module.load_prepared(layout)
    assert prepared["strategy"] == "experimenter-codex" and prepared["train_tasks"] == ["t1", "t2"]


async def test_secrets_reach_only_the_harness(tmp_path: Path, no_uv: None) -> None:
    layout = await _prepared(tmp_path)

    secrets = json.loads(layout.agent_secrets.read_text())
    assert secrets == {"AUT_MODEL_NAME": "example/model", "INFERENCE_API_KEY": "sk-host"}
    for private in (layout.agent_secrets, layout.harness_token, layout.codex_config):
        assert stat.S_IMODE(private.stat().st_mode) == 0o600
    for directory in (layout.evaluator, layout.codex_home):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    readable = [layout.inputs, layout.skills, layout.train_tasks, layout.agents_root, layout.output]
    for root in readable:
        assert "sk-host" not in "".join(path.read_text(errors="replace") for path in root.rglob("*") if path.is_file())
    assert "nope" not in layout.agent_secrets.read_text()


async def test_the_harness_configuration_matches_the_codex_entry(tmp_path: Path, no_uv: None) -> None:
    layout = await _prepared(
        tmp_path,
        CodexRunConfig(max_evaluations=40),
        EvolutionaryOptimizerConfig(builder_config={"max_fix_attempts": 2}),
    )

    harness = HarnessConfig.model_validate_json(layout.harness_config.read_text())
    document = tomlkit.parse(layout.codex_config.read_text())
    entry = document["mcp_servers"]["experimenter"]
    assert entry["url"] == f"http://127.0.0.1:{harness.port}/mcp"
    assert entry["http_headers"]["Authorization"] == f"Bearer {layout.harness_token.read_text().strip()}"
    assert harness.splits["validation"].held_out and harness.splits["validation"].dataset_dir == layout.validation_tasks
    assert harness.state_root.is_relative_to(layout.evaluator) and harness.work_root.is_relative_to(layout.evaluator)
    assert (harness.max_review_passes, harness.max_evaluations) == (3, 40)
    assert harness.allowed_hosts == ["inference.example.com"]
    assert (harness.profile.attempts, harness.profile.concurrency) == (1, 4)
    assert harness.trace_lister == layout.skills / "experimenter-codex" / "scripts" / "trace_spans.py"


async def test_the_loop_inputs_name_the_runs_paths_and_settings(tmp_path: Path, no_uv: None) -> None:
    run_config = EvolutionaryOptimizerConfig(max_rounds=4, max_proposals=2, trajectory_scorer=None)
    layout = await _prepared(tmp_path, run_config=run_config)

    text = layout.loop_inputs.read_text()
    assert f"`candidate_root`: `{layout.agents_root}`" in text
    assert f"`datasets.train`: `{layout.train_tasks}`" in text
    assert f"`ethos`: `{layout.inputs / 'ETHOS.md'}`" in text
    assert "`max_rounds`: 4." in text and "`max_proposals`: 2 per round." in text
    assert "`trajectory_scorer`: none." in text
    assert '`[{"name": "reward", "direction": "maximize"}]`' in text and "no evaluation-call limit" in text
    assert str(layout.validation_tasks) not in text


async def test_prepare_refuses_an_existing_run_and_missing_host_variables(tmp_path: Path, no_uv: None) -> None:
    layout = await _prepared(tmp_path)
    with pytest.raises(prepare_module.PrepareError, match="already prepared"):
        await prepare_module.prepare_run(_inputs(tmp_path / "again"), CodexRunConfig(), layout.root, environment={})
    with pytest.raises(prepare_module.PrepareError, match="INFERENCE_API_KEY"):
        await prepare_module.prepare_run(
            _inputs(tmp_path / "other"),
            CodexRunConfig(agent_env_from_host=["INFERENCE_API_KEY"]),
            tmp_path / "other-run",
            environment={},
        )
    assert not (tmp_path / "other-run").exists()


def test_codex_config_confines_the_session(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path / "run")
    document = codex_config(
        layout, CodexSettings(), harness_url="http://127.0.0.1:1/mcp", harness_token="t", codex_install=tmp_path / "c"
    )

    assert "model" not in document and "model_provider" not in document  # the user's Codex login decides
    assert document["approval_policy"] == "never" and "approvals_reviewer" not in document
    assert document["default_permissions"] == "experimenter"
    profile = document["permissions"]["experimenter"]
    access = dict(profile["filesystem"])
    assert access[str(layout.held_out)] == "deny" and access[str(layout.evaluator)] == "deny"
    assert str(layout.codex_home) not in access  # unlisted: unreadable, so the token stays private
    assert access[str(layout.home)] == "write" and access[str(layout.home / ".agents")] == "read"
    assert access[str(layout.workspace)] == "write" and access[str(layout.train_tasks)] == "read"
    assert profile["network"]["enabled"] is False
    # 0.154 hides MCP tools from subagents behind a tool search unless they are exposed directly.
    assert document["mcp_tool_exposure"] == "direct"
    assert document["features"]["multi_agent_v2"]["max_concurrent_threads_per_session"] == 12
    assert document["shell_environment_policy"]["inherit"] == "core"
    assert document["mcp_servers"]["experimenter"]["default_tools_approval_mode"] == "approve"
    assert str(layout.loop_inputs) in document["developer_instructions"]


def test_codex_settings_reach_the_config(tmp_path: Path) -> None:
    settings = CodexSettings(
        model="gpt-x", reasoning_effort="high", approval_policy="on-request", approvals_reviewer="auto_review"
    )
    document = codex_config(
        RunLayout.at(tmp_path), settings, harness_url="u", harness_token="t", codex_install=tmp_path
    )

    assert (document["model"], document["model_reasoning_effort"]) == ("gpt-x", "high")
    assert (document["approval_policy"], document["approvals_reviewer"]) == ("on-request", "auto_review")


@pytest.mark.parametrize(
    ("configured", "expected"), [(None, prepare_module.DEFAULT_MAX_AGENT_SETUPS), ("16", 16), ("0", None)]
)
def test_trial_setup_limit_follows_the_bridge_override(configured: str | None, expected: int | None) -> None:
    """Eight setups at once queued a round's 180 validation trials for 10-15 minutes."""
    environment = {} if configured is None else {prepare_module.MAX_AGENT_SETUPS_ENV: configured}

    assert prepare_module.max_agent_setups(environment) == expected


async def test_prepare_records_the_loop_settings_from_the_run_config(tmp_path: Path, no_uv: None) -> None:
    layout = await _prepared(tmp_path, run_config=EvolutionaryOptimizerConfig(max_rounds=7))

    config = prepare_module.load_prepared(layout)["config"]
    assert (config["max_rounds"], config["max_proposals"], config["min_rounds_before_stopping"]) == (7, 3, 3)
    assert config["trajectory_scorer"] == "goal-tree" and config["max_evaluations"] is None


async def test_prepare_refuses_a_run_config_the_codex_loop_cannot_honour(tmp_path: Path, no_uv: None) -> None:
    run_config = EvolutionaryOptimizerConfig(selector="other")

    with pytest.raises(prepare_module.PrepareError, match="selector"):
        await _prepared(tmp_path, run_config=run_config)
    assert not (tmp_path / "run").exists()


def test_codex_settings_files_are_strict(tmp_path: Path) -> None:
    path = tmp_path / "codex.yaml"
    path.write_text("max_evaluations: 20\ncodex:\n  approval_policy: never\n")
    assert load_run_config(path).max_evaluations == 20
    assert load_run_config(None) == CodexRunConfig()
    path.write_text("max_evaluation: 2\n")
    with pytest.raises(ValueError, match="max_evaluation"):
        load_run_config(path)


def test_codex_settings_name_the_new_home_of_a_loop_setting(tmp_path: Path) -> None:
    path = tmp_path / "codex.yaml"
    path.write_text("max_rounds: 2\nmax_candidates: 2\n")

    with pytest.raises(ValueError, match=r"max_candidates -> max_proposals \(per round\)"):
        load_run_config(path)


def test_the_loop_inputs_state_the_candidate_limit_terminator_and_train_batch(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path)
    plain, _ = loop_settings(EvolutionaryOptimizerConfig())
    blog, _ = loop_settings(
        EvolutionaryOptimizerConfig(max_rounds=None, max_candidates=30, terminator=None, max_train_batch_tasks=10)
    )
    plain_text = prepare_module.render_loop_inputs(layout, plain, CodexRunConfig(), ethos=None)
    blog_text = prepare_module.render_loop_inputs(layout, blog, CodexRunConfig(), ethos=None)

    assert "`max_rounds`: 15. `max_candidates`: none." in plain_text
    assert "`terminator`: `convergence`" in plain_text and "`max_train_batch_tasks`: none." in plain_text
    assert "`max_rounds`: none. `max_candidates`: 30 in total" in blog_text and "candidate_budget.py" in blog_text
    assert "`terminator`: none. Skip Round step 1" in blog_text
    assert "`max_train_batch_tasks`: 10. `train_batch_seed`: 0." in blog_text and "train_batch.py" in blog_text


def test_the_loop_inputs_state_the_builder_analyzer_source_and_progress_settings(tmp_path: Path) -> None:
    layout = RunLayout.at(tmp_path)
    plain, _ = loop_settings(EvolutionaryOptimizerConfig())
    custom, _ = loop_settings(
        EvolutionaryOptimizerConfig(
            max_rounds=None,
            max_candidates=30,
            builder_config={"max_fix_attempts": 1, "max_primary_change_units": 2},
            analyzer_config={"max_trials": 7, "max_divergent_pairs": 4},
            source=AgentSourceConfig(source_path="agent", entrypoint="agent/main.py"),
        )
    )
    plain_text = prepare_module.render_loop_inputs(layout, plain, CodexRunConfig(), ethos=None)
    custom_text = prepare_module.render_loop_inputs(layout, custom, CodexRunConfig(), ethos=None)

    assert "- Build `max_fix_attempts`: 2. `max_primary_change_units`: None." in plain_text
    assert "- Analysis `max_trials`: 5 per survivor. `max_divergent_pairs`: 3." in plain_text
    assert "- `source_path`: none. `entrypoint`: none." in plain_text
    assert "- `progress_unit`: `round`. `progress_total`: 15." in plain_text
    assert "- Build `max_fix_attempts`: 1. `max_primary_change_units`: 2." in custom_text
    assert "- Analysis `max_trials`: 7 per survivor. `max_divergent_pairs`: 4." in custom_text
    assert "- `source_path`: `agent`. `entrypoint`: `agent/main.py`." in custom_text
    assert "- `progress_unit`: `candidate`. `progress_total`: 30." in custom_text


async def test_an_endpoint_provider_replaces_the_login(
    tmp_path: Path, no_uv: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Benchmarks run unattended: Codex uses an inference endpoint whose key the sandbox cannot read."""
    catalogs: list[tuple[str, bool]] = []

    def catalog(home: Path, model: str, *, supports_parallel_tool_calls: bool) -> Path:
        catalogs.append((model, supports_parallel_tool_calls))
        path = home / "model-catalog.json"
        path.write_text('{"models": []}')
        return path

    monkeypatch.setattr(prepare_module, "write_routed_model_catalog", catalog)
    settings = CodexSettings(
        model="openai/openai/gpt-5.6-terra", provider=CodexProvider(base_url="https://inference.example.test/v1")
    )
    layout, _ = await prepare_module.prepare_run(
        _inputs(tmp_path),
        CodexRunConfig(codex=settings),
        tmp_path / "run",
        environment={"INFERENCE_API_KEY": "sk-endpoint"},
    )

    document = tomlkit.parse(layout.codex_config.read_text())
    provider = document["model_providers"][document["model_provider"]]
    assert provider["base_url"] == "https://inference.example.test/v1" and provider["wire_api"] == "responses"
    assert list(provider["auth"]["args"]) == [str(layout.codex_token)]
    assert layout.codex_token.read_text().strip() == "sk-endpoint"
    assert stat.S_IMODE(layout.codex_token.stat().st_mode) == 0o600
    assert layout.codex_token.is_relative_to(layout.evaluator)  # denied to the sandbox
    assert document["model_catalog_json"] == str(layout.codex_home / "model-catalog.json")
    assert catalogs == [("openai/openai/gpt-5.6-terra", False)]
    assert "sk-endpoint" not in layout.codex_config.read_text()
    assert start.login_problem(layout) is None


async def test_an_endpoint_provider_needs_its_key_and_a_model(tmp_path: Path, no_uv: None) -> None:
    with pytest.raises(ValueError, match="base_url"):
        CodexProvider()
    with pytest.raises(ValueError, match="needs codex.model"):
        CodexSettings(provider=CodexProvider(base_url="https://inference.example.test/v1"))
    config = CodexRunConfig(
        codex=CodexSettings(
            model="m", provider=CodexProvider(base_url="https://inference.example.test/v1", api_key_env="ENDPOINT_KEY")
        )
    )
    with pytest.raises(prepare_module.PrepareError, match="ENDPOINT_KEY"):
        await prepare_module.prepare_run(_inputs(tmp_path), config, tmp_path / "run", environment={})
    assert not (tmp_path / "run").exists()


def test_without_a_provider_codex_uses_the_users_login(tmp_path: Path) -> None:
    document = codex_config(
        RunLayout.at(tmp_path), CodexSettings(model="gpt-x"), harness_url="u", harness_token="t", codex_install=tmp_path
    )

    assert "model_provider" not in document and "model_providers" not in document


async def test_the_loops_evaluations_use_the_run_configs_timeout_multiplier(tmp_path: Path, no_uv: None) -> None:
    """The reference run evaluated in-loop candidates at 1.0 and its baseline and test split at 3.0."""
    inputs = _inputs(tmp_path)
    inputs.config.outcome_evaluator_config["agent_timeout_multiplier"] = 1.0
    layout, _ = await prepare_module.prepare_run(inputs, CodexRunConfig(), tmp_path / "run", environment={})

    assert HarnessConfig.model_validate_json(layout.harness_config.read_text()).profile.agent_timeout_multiplier == 1.0


def test_the_loop_inputs_give_the_host_commands_the_run_root(tmp_path: Path) -> None:
    """A run told the user to finalize workspace/run, the only directory its loop inputs named."""
    layout = RunLayout.at(tmp_path / "my runs" / "smoke")
    loop, _ = loop_settings(EvolutionaryOptimizerConfig())

    text = prepare_module.render_loop_inputs(layout, loop, CodexRunConfig(), ethos=None)

    root = shlex.quote(str(layout.root))
    assert f"- `run_root`: `{layout.root}`" in text
    assert f"`experimenter codex finalize --run-dir {root}`" in text and "'" in root
    assert f"`experimenter codex serve --run-dir {root}`" in text
    assert f"--run-dir {shlex.quote(str(layout.output))}" not in text
