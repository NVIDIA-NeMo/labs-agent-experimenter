# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend source loading, local candidate persistence, and terminal results."""

import asyncio
import json
import traceback
from pathlib import Path

import pytest
from doubles import make_candidate

from experimenter.entities import (
    Candidate,
    EvaluationResult,
    MetricResult,
    ResourceRef,
    RewardMap,
    RewardRecord,
    TrialResult,
)
from experimenter.experimenter import experimenter_backend as beim
from experimenter.experimenter.components.repository import AgentCloneError, AgentSource
from experimenter.experimenter.components.trace_explorer import TraceExplorer
from experimenter.experimenter.experimenter_backend import (
    LocalExperimenterBackend,
)


def _local_backend(tmp_path: Path) -> LocalExperimenterBackend:
    return LocalExperimenterBackend(path=tmp_path / "backend")


# ---------------------------------------------------------------------------
# get_agent_code — local path (unchanged behavior, returns None)
# ---------------------------------------------------------------------------


async def test_get_agent_code_local_copies_returns_none(tmp_path: Path) -> None:
    src = tmp_path / "agent"
    src.mkdir()
    (src / "main.py").write_text("print('x')\n")
    dest = tmp_path / "dest"
    source = await _local_backend(tmp_path).get_agent_code(agent=src, dest=dest)
    assert source is None
    assert (dest / "main.py").read_text() == "print('x')\n"


async def test_evaluator_context_survives_local_candidate_persistence(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text(
        json.dumps(
            {"spanId": "span-1", "traceId": "trace-1", "name": "test", "attributes": {"openinference.span.kind": "LLM"}}
        )
        + "\n",
        encoding="utf-8",
    )
    ref = ResourceRef(uri=path.as_uri(), metadata={"trace_format": "otlp", "producer": "test"})
    trial = TrialResult(
        id="trial-1",
        task_id="task-1",
        status="completed",
        trace=ref,
        metrics={"reward": MetricResult(name="reward", value=0.75)},
    )
    result = EvaluationResult(id="evaluation-1", trials=[trial], aggregate_metrics={"reward": 0.75})
    candidate = _cand()
    backend = _local_backend(tmp_path)
    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    await backend.persist_evaluation(result=result, candidate=candidate, split="validation")
    assert trial.trace.uri == ref.uri
    assert trial.trace.metadata["producer"] == "test"
    assert trial.trace.metadata["evaluation_contexts"] == [{"name": "reward", "value": 0.75, "test_id": "task-1"}]
    await backend.persist_evaluation(result=result, candidate=candidate, split="validation")
    assert len(trial.trace.metadata["evaluation_contexts"]) == 1
    from experimenter.entities import RewardRecord

    dict.__setitem__(
        candidate.rewards, "validation", RewardRecord(metrics=result.aggregate_metrics, trials=result.trials)
    )
    await backend.update_candidate(run_id=candidate.run_id, candidate=candidate)
    restored = await backend.get_candidate(run_id=candidate.run_id, candidate_label=candidate.label)
    restored_ref = restored.rewards["validation"].trials[0].trace
    assert restored_ref == trial.trace
    explorer = await TraceExplorer.from_ref(restored_ref)
    assert explorer.eval_context is not None
    assert explorer.eval_context.name == "reward"
    assert explorer.eval_context.value == 0.75
    assert explorer.eval_context.test_id == "task-1"


# ---------------------------------------------------------------------------
# get_agent_code — git source (dispatches to clone_agent_repo, returns AgentSource)
# ---------------------------------------------------------------------------


def test_get_agent_code_git_dispatches_to_clone(tmp_path, monkeypatch):  # noqa: ANN001
    calls: list[tuple[str, Path]] = []

    def fake_clone(spec: str, dest: Path, *, clone_depth: int | None = None) -> AgentSource:
        calls.append((spec, Path(dest)))
        Path(dest).mkdir(parents=True, exist_ok=True)
        return AgentSource(repo_url="ssh://git@h/g/r.git", ref="main")

    monkeypatch.setattr(beim, "clone_agent_repo", fake_clone)

    backend = _local_backend(tmp_path)
    spec = "ssh://git@h/g/r.git@main"
    dest = tmp_path / "agent-src"

    source = asyncio.run(backend.get_agent_code(agent=spec, dest=dest))
    assert source == AgentSource(repo_url="ssh://git@h/g/r.git", ref="main")
    assert calls == [(spec, dest)]


async def test_get_agent_code_git_preserves_owned_clone_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = "git clone failed for https://***@gitlab.com/org/repo.git (exit status 128)"
    failure = AgentCloneError(message)

    def fail_clone(spec: str, *_args, **_kwargs) -> AgentSource:  # noqa: ANN002, ANN003
        raise failure

    monkeypatch.setattr(beim, "clone_agent_repo", fail_clone)

    with pytest.raises(AgentCloneError) as exc_info:
        await _local_backend(tmp_path).get_agent_code(
            agent="https://gitlab.com/org/repo.git",
            dest=tmp_path / "dest",
        )

    assert exc_info.value is failure
    assert str(exc_info.value) == message
    assert exc_info.value.__cause__ is None


async def test_get_agent_code_git_suppresses_legacy_called_process_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = beim.subprocess.CalledProcessError(
        128,
        ["git", "clone", "command-secret"],
        output="stdout-secret",
        stderr="stderr-secret",
    )

    def fail_clone(spec: str, *_args, **_kwargs) -> AgentSource:  # noqa: ANN002, ANN003
        raise failure

    monkeypatch.setattr(beim, "clone_agent_repo", fail_clone)
    secrets = ("token-user", "secret-token")
    source = f"https://{secrets[0]}:{secrets[1]}@gitlab.com/org/repo.git@main"

    with pytest.raises(ValueError) as exc_info:
        await _local_backend(tmp_path).get_agent_code(agent=source, dest=tmp_path / "dest")

    formatted = "".join(traceback.format_exception(exc_info.value))
    assert str(exc_info.value) == "failed to fetch --agent 'https://***@gitlab.com/org/repo.git'"
    assert not any(secret in formatted for secret in (*secrets, "command-secret", "stdout-secret", "stderr-secret"))
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# get_ethos — local path copies to dest and returns dest
# ---------------------------------------------------------------------------


async def test_get_ethos_local_copies_to_dest_and_returns_dest(tmp_path: Path) -> None:
    ethos_file = tmp_path / "ETHOS.md"
    ethos_file.write_text("# My Agent\nDoes things.\n")
    dest = tmp_path / "workspace" / "ETHOS.md"

    result = await _local_backend(tmp_path).get_ethos(ethos=str(ethos_file), dest=dest)

    assert result == dest
    assert dest.read_text() == "# My Agent\nDoes things.\n"


async def test_get_ethos_local_missing_raises(tmp_path: Path) -> None:
    dest = tmp_path / "workspace" / "ETHOS.md"
    with pytest.raises(FileNotFoundError, match="Ethos not found"):
        await _local_backend(tmp_path).get_ethos(ethos=str(tmp_path / "nonexistent.md"), dest=dest)


async def test_get_ethos_directory_raises(tmp_path: Path) -> None:
    dest = tmp_path / "workspace" / "ETHOS.md"
    with pytest.raises(FileNotFoundError, match="Ethos not found"):
        await _local_backend(tmp_path).get_ethos(ethos=str(tmp_path), dest=dest)


async def test_persist_result_writes_report_without_rewriting_run(tmp_path: Path) -> None:
    from experimenter.entities import ExperimentRun
    from experimenter.experimenter.result import ExperimenterResult

    backend = _local_backend(tmp_path)
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="a", summary="saved summary")
    await backend.create_run(run=run)
    checkpoint = (backend._eo / "run.json").read_bytes()
    result = ExperimenterResult(summary="terminal report", run_id=run.id, progress_completed=2, winner=None)

    await backend.persist_result(result=result)

    assert (backend._eo / "run.json").read_bytes() == checkpoint
    assert (backend._eo / "OPTIMIZATION.md").read_text() == "terminal report"


async def test_persist_result_preserves_generated_optimization_report(tmp_path: Path) -> None:
    from experimenter.experimenter.result import ExperimenterResult

    backend = _local_backend(tmp_path)
    report_path = backend._eo / "OPTIMIZATION.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("# Full optimization report\n\nAdditional Metrics")

    result = ExperimenterResult(summary="compact run summary", run_id="run-1", progress_completed=2, winner=None)
    await backend.persist_result(result=result)

    assert report_path.read_text() == "# Full optimization report\n\nAdditional Metrics"


def _cand(label: str = "agent-2", run_id: str = "run-1") -> Candidate:
    return make_candidate(label=label, run_id=run_id, generation=1, ancestor="agent-0", description="edit")


def test_backend_construction_does_not_create_artifacts(tmp_path: Path) -> None:
    _local_backend(tmp_path)
    assert not (tmp_path / "backend").exists()


async def test_candidate_create_is_exclusive_and_updates_require_existing_identity(tmp_path: Path) -> None:
    backend = _local_backend(tmp_path)
    candidate = _cand()
    with pytest.raises(FileNotFoundError, match="record does not exist"):
        await backend.update_candidate(run_id=candidate.run_id, candidate=candidate)
    assert not (tmp_path / "backend").exists()

    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    path = backend._eo / "candidates" / f"{candidate.label}.json"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))

    impostor = _cand(run_id="other-run")
    with pytest.raises(ValueError, match="belongs to run"):
        await backend.update_candidate(run_id=impostor.run_id, candidate=impostor)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="belongs to run"):
        await backend.list_candidates(run_id=impostor.run_id)
    assert path.read_bytes() == before


async def test_candidate_corruption_and_filename_mismatch_do_not_mutate_store(tmp_path: Path) -> None:
    backend = _local_backend(tmp_path)
    candidate = _cand()
    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    path = backend._eo / "candidates" / f"{candidate.label}.json"
    path.write_text("{broken")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        await backend.update_candidate(run_id=candidate.run_id, candidate=candidate)
    assert path.read_bytes() == before

    path.write_text(_cand(label="agent-3").model_dump_json())
    before = path.read_bytes()
    with pytest.raises(ValueError, match="filename and label"):
        await backend.list_candidates(run_id=candidate.run_id)
    assert path.read_bytes() == before


async def test_run_update_and_create_refuse_corrupt_or_foreign_checkpoint(tmp_path: Path) -> None:
    from experimenter.entities import ExperimentRun

    backend = _local_backend(tmp_path)
    run = ExperimentRun(id="run-1", strategy="evolutionary", agent="agent")
    await backend.create_run(run=run)
    path = backend._eo / "run.json"
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        await backend.create_run(run=run)
    foreign = ExperimentRun(id="run-2", strategy="evolutionary", agent="agent")
    with pytest.raises(ValueError, match="belongs to"):
        await backend.update_run(run=foreign)
    assert path.read_bytes() == before

    path.write_text("{broken")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        await backend.update_run(run=run)
    assert path.read_bytes() == before


@pytest.mark.parametrize("loss", ["slim", "changed-metrics", "missing-channel"])
async def test_candidate_update_rejects_serialized_evidence_loss(tmp_path: Path, loss: str) -> None:
    artifact = tmp_path / "agent-1"
    artifact.mkdir()
    (artifact / "main.py").write_text("original code")
    candidate = make_candidate(
        label="agent-1",
        artifact=artifact.as_uri(),
        rewards={
            "validation": RewardRecord(
                metrics={"reward": 0.5}, trials=[TrialResult(id="trial", task_id="task", status="completed")]
            )
        },
    )
    backend = _local_backend(tmp_path)
    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    payload = {**candidate.model_dump(), "rewards": {}} if loss == "missing-channel" else candidate.slim().model_dump()
    if loss == "changed-metrics":
        payload["rewards"]["validation"]["metrics"] = {"reward": 0.75}
    reconstructed = Candidate.model_validate_json(json.dumps(payload))
    assert reconstructed._slim is False
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="trial evidence"):
        await backend.update_candidate(run_id=candidate.run_id, candidate=reconstructed)

    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("field", ["ancestor", "generation", "generated_from", "artifact", "description"])
async def test_candidate_update_rejects_reconstructed_frozen_metadata(tmp_path: Path, field: str) -> None:
    candidate = _cand()
    backend = _local_backend(tmp_path)
    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    payload = candidate.model_dump()
    if field == "ancestor":
        payload["ancestor"] = payload["generated_from"]["ancestor"] = "agent-9"
    elif field == "description":
        payload["description"] = payload["generated_from"]["description"] = "rewritten origin"
    elif field == "generated_from":
        payload[field]["payload"] = {"rewritten": True}
    elif field == "generation":
        payload[field] = 99
    else:
        payload[field] = ResourceRef(uri="file:///other/agent-2").model_dump()
    reconstructed = Candidate.model_validate(payload)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="immutable"):
        await backend.update_candidate(run_id=candidate.run_id, candidate=reconstructed)

    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


async def test_candidate_update_accepts_fresh_evaluation_and_score_only_channels(tmp_path: Path) -> None:
    candidate = make_candidate(
        rewards={
            "train": RewardRecord(
                metrics={"reward": 0.5}, trials=[TrialResult(id="old", task_id="task", status="completed")]
            )
        },
    )
    backend = _local_backend(tmp_path)
    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    candidate.rewards = RewardMap(
        {
            "train": RewardRecord(
                metrics={"reward": 0.5}, trials=[TrialResult(id="new", task_id="task", status="completed")]
            ),
            "validation-trajectory": RewardRecord(metrics={"aggregate": 0.75}),
        }
    )
    candidate.killed_generation = 2
    await backend.update_candidate(run_id=candidate.run_id, candidate=candidate)
    restored = await backend.get_candidate(run_id=candidate.run_id, candidate_label=candidate.label)
    assert restored.rewards["train"].trials[0].id == "new"
    assert restored.rewards["validation-trajectory"].metrics == {"aggregate": 0.75}
    assert restored.killed_generation == 2


async def test_candidate_update_rejects_dropped_trajectory_explanations(tmp_path: Path) -> None:
    candidate = _cand()
    candidate.trajectory_detail = {"node": {"task": {"reward": 0.5, "explanation": "observed evidence"}}}
    backend = _local_backend(tmp_path)
    await backend.create_candidate(run_id=candidate.run_id, candidate=candidate)
    reconstructed = Candidate.model_validate_json(candidate.slim().model_dump_json())
    path = backend._eo / "candidates" / f"{candidate.label}.json"
    before = path.read_bytes()

    with pytest.raises(ValueError, match="trajectory evidence"):
        await backend.update_candidate(run_id=candidate.run_id, candidate=reconstructed)

    assert path.read_bytes() == before
