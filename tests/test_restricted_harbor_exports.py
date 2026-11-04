# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Held-out result exports keep Harbor results and traces, excluding verifier files."""

import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from experimenter.entities import EvaluationResult, ResourceRef
from experimenter.experimenter.components.evaluator.harbor import HarborDataset, trials_from_job_dir
from experimenter.experimenter.components.evaluator.remote_harbor import (
    RemoteHarborEvaluatorConfig,
    RemoteHarborOutcomeEvaluator,
)
from experimenter.experimenter.components.trace_explorer import TraceExplorer
from experimenter.harbor_bridge.archives import create_directory_archive, extract_directory_archive
from experimenter.harbor_bridge.contracts import (
    ArchiveReference,
    EnvelopeTask,
    EvaluationEnvelope,
    EvaluationSubmission,
    RunProfile,
)
from experimenter.harbor_bridge.envelopes import register_dataset_envelope, transport_tree_digest
from experimenter.harbor_bridge.service import HarborBridgeSettings, create_app

_TOKEN = "restricted-export-test-token"
_TRACE = (
    json.dumps(
        {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": "1" * 32,
                                    "spanId": "2" * 16,
                                    "name": "candidate.solve",
                                    "startTimeUnixNano": "1000000000",
                                    "endTimeUnixNano": "1001000000",
                                    "attributes": [
                                        {"key": "openinference.span.kind", "value": {"stringValue": "CHAIN"}}
                                    ],
                                }
                            ]
                        }
                    ]
                }
            ]
        }
    )
    + "\n"
)
_LABEL = "PRIVATE_VALIDATION_LABEL"


class HeldOutRunner:
    def __init__(self, *, multi_step: bool = False) -> None:
        self.multi_step = multi_step

    async def run(
        self,
        *,
        submission: EvaluationSubmission,
        profile: RunProfile,
        candidate_dir: Path,
        dataset_dir: Path,
        work_dir: Path,
    ) -> EvaluationResult:
        del profile, candidate_dir
        job = work_dir / "results" / submission.request_id
        trial = job / "task__0"
        artifacts = trial / "steps" / "first" / "artifacts" if self.multi_step else trial / "artifacts"
        trace = artifacts / "traces" / "trace.jsonl"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text(_TRACE)
        (trace.parent / "not-a-trace.txt").write_text(_LABEL)
        (trial / "verifier").mkdir(exist_ok=True)
        (trial / "verifier" / "test-stdout.txt").write_text(_LABEL)
        (trial / "verifier" / "gold.json").write_text(json.dumps({"answer": _LABEL}))
        (artifacts / "output.txt").write_text(_LABEL)
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "trial_name": "task__0",
                    "task_name": "task",
                    "config": {"task": {"path": str(dataset_dir / "task")}},
                    "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5},
                    "verifier_result": {"rewards": {"reward": 0.75}},
                }
            )
        )
        dataset = HarborDataset.from_path(dataset_dir)
        trials = trials_from_job_dir(job, dataset.tasks)
        trials[0].outputs["verifier"] = ResourceRef(uri=(dataset_dir / "task" / "tests").as_uri())
        return EvaluationResult(id="held-out", aggregate_metrics={"reward": 0.75}, trials=trials)


def _submit(
    tmp_path: Path, runner: HeldOutRunner, *, restricted: bool = True, restart: bool = False
) -> tuple[dict, Path, Path]:
    source = tmp_path / "source" / "task"
    (source / "tests").mkdir(parents=True)
    (source / "instruction.md").write_text("Solve this task")
    (source / "task.toml").write_text('[task]\nname="task"\n')
    (source / "tests" / "test.sh").write_text(_LABEL)
    registered = register_dataset_envelope(
        source.parent, catalog_root=tmp_path / "catalog", name="validation", restricted=restricted
    )
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "main.py").write_text("print('candidate answer')\n")
    archive = tmp_path / "candidate.tar"
    create_directory_archive(candidate, archive)
    submission = EvaluationSubmission(
        # The caller's name must not override the host envelope policy.
        request_id="agent-1-train",
        candidate_label="agent-1",
        candidate=ArchiveReference(digest=transport_tree_digest(candidate)),
        envelope=EvaluationEnvelope(
            id=registered.manifest.envelope_id,
            digest=registered.manifest.envelope_digest,
            tasks=[EnvelopeTask(task_id="task")],
        ),
        run_profile="smoke",
    )
    headers = {"Authorization": f"Bearer {_TOKEN}"}
    for _ in range(2 if restart else 1):
        app = create_app(
            settings=HarborBridgeSettings(
                storage_root=tmp_path / "jobs", catalog_root=tmp_path / "catalog", token=_TOKEN
            ),
            runner=runner,
        )
        with TestClient(app) as client:
            accepted = client.post(
                "/v1/evaluations",
                headers=headers,
                data={"metadata": submission.model_dump_json()},
                files={"candidate": ("candidate.tar", archive.read_bytes(), "application/x-tar")},
            )
            assert accepted.status_code == 202, accepted.text
            for _ in range(1000):
                status = client.get(f"/v1/evaluations/{submission.request_id}", headers=headers).json()
                if status["state"] not in {"pending", "running"}:
                    break
                time.sleep(0.01)
            assert status["state"] == "completed", status
            downloaded = client.get(f"/v1/evaluations/{submission.request_id}/artifacts", headers=headers)
            assert downloaded.status_code == 200
    exported = tmp_path / "exported.tar"
    exported.write_bytes(downloaded.content)
    extracted = tmp_path / "sandbox"
    extract_directory_archive(exported, extracted)
    assert transport_tree_digest(extracted) == downloaded.headers["X-Experimenter-Artifact-Digest"]
    return status["result"], extracted, tmp_path / "jobs" / submission.request_id


@pytest.mark.parametrize("multi_step", [False, True])
@pytest.mark.parametrize("restart", [False, True])
def test_restricted_export_contains_only_results_and_traces(tmp_path: Path, multi_step: bool, restart: bool) -> None:
    result, sandbox, host = _submit(tmp_path, HeldOutRunner(multi_step=multi_step), restart=restart)
    files = [path for path in sandbox.rglob("*") if path.is_file()]
    assert sorted(path.name for path in files) == ["result.json", "trace.jsonl"]
    assert next(path for path in files if path.name == "trace.jsonl").read_text() == _TRACE
    raw_result = json.loads(next(path for path in files if path.name == "result.json").read_text())
    assert raw_result["verifier_result"]["rewards"] == {"reward": 0.75}
    assert all(_LABEL not in path.read_text() for path in files)
    trial = result["trials"][0]
    assert trial["metrics"]["reward"]["value"] == 0.75
    assert trial["metrics"]["reward"]["spec"]["ref"] is None
    assert trial["metadata"] == {"n_input_tokens": 10, "n_output_tokens": 5}
    assert trial["outputs"] == {}
    assert trial["trace"]["uri"].endswith("/trace.jsonl")
    assert set(trial["resources"]) == {
        "result",
        "trace:steps/first/traces/trace.jsonl" if multi_step else "trace:traces/trace.jsonl",
    }
    assert any(path.read_text() == _LABEL for path in host.rglob("test-stdout.txt"))
    assert (host / "dataset" / "task" / "tests" / "test.sh").read_text() == _LABEL


def test_unrestricted_export_retains_training_diagnostics(tmp_path: Path) -> None:
    result, sandbox, _ = _submit(tmp_path, HeldOutRunner(), restricted=False)
    assert any(path.read_text() == _LABEL for path in sandbox.rglob("test-stdout.txt"))
    assert any(path.read_text() == _LABEL for path in sandbox.rglob("test.sh"))
    assert result["trials"][0]["metrics"]["reward"]["spec"]["ref"] is not None


async def test_remote_client_relinks_restricted_trace_for_trajectory_scoring(tmp_path: Path) -> None:
    payload, sandbox, _ = _submit(tmp_path, HeldOutRunner())
    result = EvaluationResult.model_validate(payload)
    content = (tmp_path / "exported.tar").read_bytes()
    digest = transport_tree_digest(sandbox)
    options = RemoteHarborEvaluatorConfig(bridge_url="http://bridge.test")
    evaluator = RemoteHarborOutcomeEvaluator(options, experiment_dir=tmp_path)
    staging = tmp_path / "staging"
    staging.mkdir()
    result_dir = tmp_path / "remote-result"
    result_dir.mkdir()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=content, headers={"X-Experimenter-Artifact-Digest": digest})
    )
    async with httpx.AsyncClient(transport=transport) as client:
        await evaluator._materialize_result_artifacts(
            client,
            job_id="agent-1-train",
            result=result,
            headers={},
            staging=staging,
            result_dir=result_dir,
            options=options,
        )
    trace = result.trials[0].trace
    assert trace is not None
    explorer = await TraceExplorer.from_ref(trace)
    assert explorer.raw_spans[0].name == "candidate.solve"
    assert Path(trace.uri.removeprefix("file://")).is_relative_to(result_dir)
    assert sorted(path.name for path in result_dir.rglob("*") if path.is_file()) == ["result.json", "trace.jsonl"]
