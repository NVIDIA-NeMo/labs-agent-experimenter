# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``run_experimenter`` wires the CLI's inputs into one :class:`ExperimentRunner`.

What the runner then does with them is covered by the runner's own tests; these check
the hand-off, and that each run owns and closes its model clients.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import pytest

from experimenter.entities import DatasetRef
from experimenter.experimenter import run as experimenter_run
from experimenter.experimenter.experimenter_backend import LocalExperimenterBackend
from experimenter.experimenter.result import ExperimenterResult
from experimenter.experimenter.strategies.evolutionary import EvolutionaryOptimizerConfig
from experimenter.model_clients import ConfiguredModelRefs, ModelConnection


@dataclass
class ObservabilityRecorder:
    output_dirs: list[Path] = field(default_factory=list)
    shutdown_count: int = 0

    def setup(self, *, output_dir: Path) -> Self:
        self.output_dirs.append(output_dir)
        return self

    def shutdown(self) -> None:
        self.shutdown_count += 1


@pytest.fixture(autouse=True)
def observability(
    monkeypatch: pytest.MonkeyPatch,
) -> ObservabilityRecorder:
    recorder = ObservabilityRecorder()
    monkeypatch.setattr(experimenter_run, "setup_experimenter_observability", recorder.setup)
    return recorder


@dataclass
class ClosingModelClients:
    """Stands in for the resolved direct model clients."""

    default: object = "default"
    fast: object = "fast"
    refs: ConfiguredModelRefs = ConfiguredModelRefs(
        default=ModelConnection(model="quality", endpoint="https://models.example/v1"),
    )
    closed: bool = False
    resolved_refs: ConfiguredModelRefs | None = None

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def model_clients(monkeypatch: pytest.MonkeyPatch) -> ClosingModelClients:
    clients = ClosingModelClients()

    async def resolve(refs: ConfiguredModelRefs | None) -> ClosingModelClients:
        clients.resolved_refs = refs
        return clients

    monkeypatch.setattr(experimenter_run, "resolve_model_clients", resolve)
    return clients


@dataclass
class ExperimentRunPaths:
    agent: Path
    train: Path
    validation: Path
    experiment: Path


@dataclass
class BackendFactoryCall:
    experiments_output: str


@dataclass
class AgentFactoryCall:
    working_dir: Path
    candidate_root: Path
    config: EvolutionaryOptimizerConfig


@dataclass
class RecordingRunner:
    """Stands in for the real runner and keeps the kwargs it was constructed with."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, **kwargs: Any) -> "RecordingRunner":
        self.calls.append(kwargs)
        return self

    async def run(self) -> ExperimenterResult:
        return ExperimenterResult(summary="optimization complete", run_id="run-1", progress_completed=1)


def _make_run_paths(tmp_path: Path) -> ExperimentRunPaths:
    agent = tmp_path / "agent"
    train = tmp_path / "train"
    validation = tmp_path / "validation"
    for path in (agent, train, validation):
        path.mkdir()
    return ExperimentRunPaths(
        agent=agent,
        train=train,
        validation=validation,
        experiment=tmp_path / "experiment",
    )


@pytest.mark.asyncio
async def test_run_experimenter_builds_and_runs_complete_local_contract(
    model_clients: ClosingModelClients,
    observability: ObservabilityRecorder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_run_paths(tmp_path)
    backend = LocalExperimenterBackend(path=tmp_path / "backend")
    optimizer_config = EvolutionaryOptimizerConfig(max_rounds=2)
    strategy = object()
    runner = RecordingRunner()
    backend_calls: list[BackendFactoryCall] = []
    agent_calls: list[AgentFactoryCall] = []

    def make_backend(
        *,
        experiments_output: str,
    ) -> LocalExperimenterBackend:
        backend_calls.append(BackendFactoryCall(experiments_output=experiments_output))
        return backend

    def build_agent(
        *,
        working_dir: Path,
        candidate_root: Path,
        config: EvolutionaryOptimizerConfig,
        framework_skills_dirs: list[Path] | None,
    ) -> object:
        assert framework_skills_dirs is None
        agent_calls.append(AgentFactoryCall(working_dir=working_dir, candidate_root=candidate_root, config=config))
        return strategy

    monkeypatch.setattr(experimenter_run, "make_experimenter_backend", make_backend)
    monkeypatch.setattr(experimenter_run, "build_experimenter_agent", build_agent)
    monkeypatch.setattr(experimenter_run, "ExperimentRunner", runner)

    train_dataset = DatasetRef(uri=str(paths.train))
    validation_dataset = DatasetRef(uri=str(paths.validation))

    summary = await experimenter_run.run_experimenter(
        agent=paths.agent,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        experiment_dir=paths.experiment,
        config=optimizer_config,
    )

    assert summary == "optimization complete"
    assert observability.output_dirs == [paths.experiment.resolve()]
    assert observability.shutdown_count == 1
    assert backend_calls == [BackendFactoryCall(experiments_output=str(paths.experiment.resolve()))]
    expected_candidate_root = paths.experiment.resolve() / "eval-and-optimize" / "agents"
    assert [(c.working_dir, c.candidate_root, c.config) for c in agent_calls] == [
        (paths.experiment.resolve(), expected_candidate_root, optimizer_config)
    ]
    assert model_clients.resolved_refs.default.model == "fake"
    assert model_clients.closed

    (call,) = runner.calls
    assert call["backend"] is backend
    assert call["strategy"] is strategy
    assert call["config"] is optimizer_config
    assert "workspace" not in call
    assert call["root"] == paths.experiment.resolve()
    assert call["candidate_root"] == expected_candidate_root
    # ``agent`` is forwarded verbatim (it may be a git url@ref); the runner resolves it.
    assert call["agent"] == paths.agent
    assert call["train_dataset"] == train_dataset
    assert call["validation_dataset"] == validation_dataset
    assert call["ethos"] is None


@pytest.mark.asyncio
async def test_run_experimenter_forwards_ethos_uri(
    model_clients: ClosingModelClients,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_run_paths(tmp_path)
    runner = RecordingRunner()

    monkeypatch.setattr(experimenter_run, "make_experimenter_backend", lambda **_: object())
    monkeypatch.setattr(experimenter_run, "build_experimenter_agent", lambda **_: object())
    monkeypatch.setattr(experimenter_run, "ExperimentRunner", runner)

    ethos_uri = "/path/to/ETHOS.md"
    await experimenter_run.run_experimenter(
        agent=paths.agent,
        ethos=ethos_uri,
        train_dataset=DatasetRef(uri=str(paths.train)),
        validation_dataset=DatasetRef(uri=str(paths.validation)),
        experiment_dir=paths.experiment,
        config=EvolutionaryOptimizerConfig(),
    )

    assert runner.calls[0]["ethos"] == ethos_uri


@pytest.mark.asyncio
async def test_run_experimenter_shuts_down_observability_when_backend_creation_fails(
    model_clients: ClosingModelClients,
    observability: ObservabilityRecorder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_run_paths(tmp_path)

    def fail_backend_creation(**_: object) -> object:
        raise RuntimeError("backend creation failed")

    monkeypatch.setattr(experimenter_run, "make_experimenter_backend", fail_backend_creation)

    with pytest.raises(RuntimeError, match="backend creation failed"):
        await experimenter_run.run_experimenter(
            agent=paths.agent,
            train_dataset=DatasetRef(uri=str(paths.train)),
            validation_dataset=DatasetRef(uri=str(paths.validation)),
            experiment_dir=paths.experiment,
            config=EvolutionaryOptimizerConfig(),
        )

    assert observability.shutdown_count == 1


@pytest.mark.parametrize("failure_stage", ["build", "run"])
async def test_run_closes_owned_model_clients_after_failure(
    failure_stage: str,
    model_clients: ClosingModelClients,
    observability: ObservabilityRecorder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_run_paths(tmp_path)
    monkeypatch.setattr(experimenter_run, "make_experimenter_backend", lambda **_: object())

    def build_agent(**_: object) -> object:
        if failure_stage == "build":
            raise RuntimeError("agent construction failed")
        return object()

    class FailingRunner:
        def __init__(self, **_: object) -> None:
            pass

        async def run(self) -> None:
            raise RuntimeError("strategy execution failed")

    monkeypatch.setattr(experimenter_run, "build_experimenter_agent", build_agent)
    monkeypatch.setattr(experimenter_run, "ExperimentRunner", FailingRunner)
    with pytest.raises(RuntimeError, match="failed"):
        await experimenter_run.run_experimenter(
            agent=paths.agent,
            train_dataset=DatasetRef(uri=str(paths.train)),
            validation_dataset=DatasetRef(uri=str(paths.validation)),
            experiment_dir=paths.experiment,
            config=EvolutionaryOptimizerConfig(),
        )
    assert model_clients.closed
    assert observability.shutdown_count == 1


@pytest.mark.parametrize("invalid_input", ["agent", "train", "validation", "endpoint", "credential"])
async def test_invalid_run_inputs_fail_before_artifacts_or_clients(
    invalid_input: str,
    model_clients: ClosingModelClients,
    observability: ObservabilityRecorder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paths = _make_run_paths(tmp_path)
    agent = None if invalid_input == "agent" else paths.agent
    train = tmp_path / "missing-train" if invalid_input == "train" else paths.train
    validation = tmp_path / "missing-validation" if invalid_input == "validation" else paths.validation
    credential = "EXPERIMENTER_TEST_MISSING_CREDENTIAL" if invalid_input == "credential" else None
    if credential is not None:
        monkeypatch.delenv(credential, raising=False)
    connection = ModelConnection(
        model="test",
        endpoint="invalid" if invalid_input == "endpoint" else "https://models.example/v1",
        api_key_env=credential,
    )
    refs = ConfiguredModelRefs(default=connection)
    with pytest.raises(ValueError):
        await experimenter_run.run_experimenter(
            agent=agent,
            train_dataset=DatasetRef(uri=str(train)),
            validation_dataset=DatasetRef(uri=str(validation)),
            experiment_dir=paths.experiment,
            config=EvolutionaryOptimizerConfig(),
            model_refs=refs,
        )
    assert not paths.experiment.exists()
    assert observability.output_dirs == []
    assert model_clients.resolved_refs is None


@pytest.mark.parametrize("case", ["corrupt", "completed", "strategy-mismatch"])
async def test_public_run_rejects_checkpoint_before_observability(
    tmp_path: Path, observability: ObservabilityRecorder, case: str
) -> None:
    paths = _make_run_paths(tmp_path)
    checkpoint = paths.experiment / "eval-and-optimize" / "run.json"
    checkpoint.parent.mkdir(parents=True)
    payload = {"id": "saved", "strategy": "evolutionary", "agent": str(paths.agent), "status": "failed"}
    if case == "completed":
        payload["status"] = "completed"
    elif case == "strategy-mismatch":
        payload["strategy"] = "autosaddler"
    checkpoint.write_text("{torn" if case == "corrupt" else json.dumps(payload))
    before = {
        str(p.relative_to(paths.experiment)): p.read_bytes() if p.is_file() else None
        for p in paths.experiment.rglob("*")
    }
    with pytest.raises(ValueError):
        await experimenter_run.run_experimenter(
            agent=paths.agent,
            train_dataset=DatasetRef(uri=str(paths.train)),
            validation_dataset=DatasetRef(uri=str(paths.validation)),
            experiment_dir=paths.experiment,
            config=EvolutionaryOptimizerConfig(),
        )
    assert observability.output_dirs == []
    assert before == {
        str(p.relative_to(paths.experiment)): p.read_bytes() if p.is_file() else None
        for p in paths.experiment.rglob("*")
    }
