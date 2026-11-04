# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from cli_openshell import mock_openshell_launch
from click.testing import Result
from nooa import GenerationError
from typer.testing import CliRunner

from experimenter import cli
from experimenter.entities import DatasetRef
from experimenter.experimenter.strategies.evolutionary import EvolutionaryOptimizerConfig
from experimenter.preflight import Probes


@pytest.fixture(autouse=True)
def quiet_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-preflight runs inside the experiment flow; make it pass deterministically.

    These tests pin the CLI→runner contract, not preflight behavior (that lives
    in test_cli_profile.py / test_preflight.py), so probes never hit the system.
    """
    monkeypatch.setattr(
        cli,
        "_PREFLIGHT_PROBES",
        Probes(
            run_cmd=lambda argv: (0, "ok"),
            http_ok=lambda url: True,
        ),
    )


@pytest.fixture(autouse=True)
def hermetic_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run from an isolated directory: profile discovery walks up from cwd, so
    an optimizer.yaml in any ancestor of the checkout must never leak in."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "resolve_runtime_image_source", lambda: None)


@dataclass
class CapturedExperimentRun:
    agent: str | Path
    train_dataset: DatasetRef
    validation_dataset: DatasetRef
    experiment_dir: Path
    config: EvolutionaryOptimizerConfig
    ethos: str | None
    framework_skills_dirs: list[Path] | None


@dataclass
class ExperimentCliPaths:
    agent: Path
    train: Path
    validation: Path
    template: Path
    experiment: Path

    def args(self) -> list[str]:
        return [
            "--agent",
            str(self.agent),
            "--train-dataset",
            str(self.train),
            "--validation-dataset",
            str(self.validation),
            "--experiment-dir",
            str(self.experiment),
        ]


class ExperimentRunRecorder:
    def __init__(self, result: str = "experiment-summary") -> None:
        self.captured: CapturedExperimentRun | None = None
        self.result = result

    async def __call__(
        self,
        *,
        agent: str | Path,
        train_dataset: DatasetRef,
        validation_dataset: DatasetRef,
        experiment_dir: Path,
        config: EvolutionaryOptimizerConfig,
        ethos: str | None = None,
        framework_skills_dirs: list[Path] | None = None,
    ) -> str:
        self.captured = CapturedExperimentRun(
            agent=agent,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            experiment_dir=experiment_dir,
            config=config,
            ethos=ethos,
            framework_skills_dirs=framework_skills_dirs,
        )
        return self.result


def _make_dir(path: Path) -> Path:
    path.mkdir(exist_ok=True)
    return path


def _make_paths(tmp_path: Path) -> ExperimentCliPaths:
    template = _make_dir(tmp_path / "template")
    (template / "task.toml").write_text('[task]\nname = "org/test-template"\n', encoding="utf-8")
    (template / "instruction.md").write_text("Test task instructions.\n", encoding="utf-8")
    agent = _make_dir(tmp_path / "agent")
    (agent / "harbor_wrapper.py").write_text("class WrappedAgent:\n    pass\n", encoding="utf-8")
    for split in ("train", "validation"):
        task = tmp_path / split / "task-1"
        task.mkdir(parents=True)
        (task / "task.toml").write_text("", encoding="utf-8")
    return ExperimentCliPaths(
        agent=agent,
        train=_make_dir(tmp_path / "train"),
        validation=_make_dir(tmp_path / "validation"),
        template=template,
        experiment=tmp_path / "experiment",
    )


def _run_experiment(args: list[str]) -> Result:
    app = cli.ExperimenterCLI().get_cli()
    return CliRunner().invoke(app, ["run", *args])


async def _fail_if_runner_starts(**_: object) -> str:
    raise AssertionError("invalid CLI input must not start the experimenter runner")


def test_cli_unknown_strategy_reports_error_before_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _make_paths(tmp_path)
    config = tmp_path / "unknown-strategy.yaml"
    config.write_text("strategy: does-not-exist\n", encoding="utf-8")
    preflight = Mock(side_effect=AssertionError("unknown strategy must fail before preflight"))
    monkeypatch.setattr(cli, "check_environment", preflight)
    result = _run_experiment([*paths.args(), "--config", str(config)])
    assert result.exit_code == 1
    assert "no strategy registered as 'does-not-exist'" in result.output
    assert "known strategy:" in result.output
    assert "Traceback" not in result.output
    assert isinstance(result.exception, SystemExit)
    preflight.assert_not_called()
    assert not paths.experiment.exists()


def test_cli_help_exposes_only_run_and_doctor() -> None:
    app = cli.ExperimenterCLI().get_cli()
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "run" in result.output
    assert "doctor" in result.output
    assert "analyze" not in result.output
    assert "analysis" not in result.output


@pytest.mark.parametrize("registry_backed", [False, True], ids=["local-baseline", "pinned-registry-baseline"])
def test_run_stages_explicit_shared_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_backed: bool
) -> None:
    paths = _make_paths(tmp_path)
    donor = tmp_path / "shared-baseline"
    donor.mkdir()
    provenance = None
    if registry_backed:
        from benchmarks.source import load_registries

        repository = tmp_path / "registry"
        repository.mkdir()
        subprocess.run(["git", "init", "-q", str(repository)], check=True)
        subprocess.run(["git", "-C", str(repository), "config", "user.email", "test@example.test"], check=True)
        subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
        (repository / "benchmark-registry.yaml").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "default_benchmark": "example@1",
                    "benchmarks": [
                        {
                            "id": "example",
                            "version": "1",
                            "description": "Example",
                            "dataset": "example@1",
                            "baselines": ["example-agent@1"],
                        }
                    ],
                }
            )
        )
        (repository / "baseline-registry.yaml").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "baselines": [
                        {
                            "id": "example-agent",
                            "version": "1",
                            "description": "Example",
                            "source": {"commit": "b" * 40, "path": "examples/agent"},
                            "agent_spec": "# Agent\n",
                        }
                    ],
                }
            )
        )
        (repository / "registry.json").write_text("{}\n")
        subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repository), "commit", "-qm", "registry"], check=True)
        commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
        cache = tmp_path / "cache"
        monkeypatch.setenv("EXPERIMENTER_BENCHMARK_CACHE_DIR", str(cache))
        loaded, _ = load_registries(str(repository), commit, cache)
        provenance = {"dataset": "example@1", "resolved_commit": commit, "digests": loaded.registry_digests}
        config = {
            "benchmark": {"dataset": "example@1"},
            "registry": {
                "repository": str(repository),
                "resolved_commit": commit,
                "digests": loaded.registry_digests,
            },
        }
    else:
        config = {"registry": {"digests": {"local_dataset": "abc"}}}
    (donor / "resolved-config.yaml").write_text(json.dumps(config))
    prepared = SimpleNamespace(
        root=paths.experiment / "openshell-runtime",
        sandbox_input=tmp_path / "input",
        catalog_root=tmp_path / "catalog",
        agent_env={},
    )
    staged: list[tuple[Path, Path, object]] = []

    async def prepare(*args: object, **kwargs: object) -> SimpleNamespace:
        return prepared

    monkeypatch.setattr(cli, "_OPEN_SHELL_PREPARER", prepare)
    monkeypatch.setattr(
        cli,
        "stage_prepared_baseline",
        lambda source, destination, **kwargs: staged.append((source, destination, kwargs["registry_provenance"])),
    )
    monkeypatch.setattr(
        cli,
        "_OPEN_SHELL_LAUNCHER",
        lambda *args, **kwargs: cli.OpenShellLaunchResult(output="done", image="test", image_id="test"),
    )
    result = _run_experiment([*paths.args(), "--reuse-baseline-from", str(donor)])
    assert result.exit_code == 0, result.output
    assert staged == [(donor, prepared.root / "host/bridge/baseline-reuse", provenance)]
    assert "No shared baseline supplied" not in result.output


@pytest.mark.parametrize(
    ("config_body", "expected_config", "expected_output"),
    [
        pytest.param(
            "max_rounds: 2\noutcome_evaluator_config:\n  max_attempts: 3\n",
            EvolutionaryOptimizerConfig.model_validate(
                {"max_rounds": 2, "outcome_evaluator_config": {"max_attempts": 3}}
            ),
            "configured-summary",
            id="with-config",
        ),
        pytest.param(
            None,
            EvolutionaryOptimizerConfig(),
            "default-config-summary",
            id="without-config",
        ),
    ],
)
def test_experiment_cli_passes_dataset_driven_contract_to_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_body: str | None,
    expected_config: EvolutionaryOptimizerConfig,
    expected_output: str,
) -> None:
    paths = _make_paths(tmp_path)
    runner = ExperimentRunRecorder(result=expected_output)
    mock_openshell_launch(monkeypatch, runner)
    args = paths.args()

    if config_body is not None:
        # NOT named optimizer.yaml: that would collide with profile discovery
        # from the hermetic cwd — a run config is not a profile.
        config_path = tmp_path / "run-config.yaml"
        config_path.write_text(config_body, encoding="utf-8")
        args.extend(["--config", str(config_path)])

    result = _run_experiment(args)

    assert result.exit_code == 0
    assert result.output.strip().endswith(expected_output)
    assert "No shared baseline supplied" in result.output
    assert "strongly recommended" in result.output
    assert "--reuse-baseline-from" in result.output
    assert runner.captured is not None
    # The CLI passes --agent through verbatim (a str); resolution / git-cloning
    # happens inside the loop via backend.get_agent_code().
    assert runner.captured.agent == str(paths.agent)
    assert runner.captured.train_dataset == DatasetRef(uri=str(paths.train), metadata={"id": "train"})
    assert runner.captured.validation_dataset == DatasetRef(uri=str(paths.validation), metadata={"id": "validation"})
    assert runner.captured.experiment_dir == paths.experiment
    assert runner.captured.config == expected_config


@pytest.mark.parametrize(
    ("extra_args", "config_body", "expected_exit_code", "expected_errors"),
    [
        pytest.param(
            (),
            "max_rounds: [",
            1,
            ("while parsing a flow node",),
            id="malformed-yaml",
        ),
        pytest.param(
            (),
            "max_rounds: not-an-int\n",
            1,
            ("max_rounds", "Input should be a valid integer"),
            id="invalid-schema",
        ),
    ],
)
def test_experiment_cli_reports_expected_errors_without_starting_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: tuple[str, ...],
    config_body: str | None,
    expected_exit_code: int,
    expected_errors: tuple[str, ...],
) -> None:
    paths = _make_paths(tmp_path)
    args = [*paths.args(), *extra_args]

    if config_body is not None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text(config_body, encoding="utf-8")
        args.extend(["--config", str(config_path)])

    mock_openshell_launch(monkeypatch, _fail_if_runner_starts)

    result = _run_experiment(args)

    assert result.exit_code == expected_exit_code
    for expected_error in expected_errors:
        assert expected_error in result.output


def test_experiment_cli_exits_nonzero_when_evaluation_has_no_scores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def fail_no_scores(**_: object) -> str:
        raise ValueError("Evaluation agent-validation produced no scoreable metrics from 3 trial(s)")

    paths = _make_paths(tmp_path)
    mock_openshell_launch(monkeypatch, fail_no_scores)

    result = _run_experiment(paths.args())

    assert result.exit_code == 1
    assert "produced no scoreable metrics from 3 trial(s)" in result.output


def test_experiment_cli_reports_a_failed_generation_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A step the model cannot finish exits 1 and repeats what the harness reported."""

    async def fail_generation(**_: object) -> str:
        raise GenerationError(
            "return_result validation failed after 3 attempts.\nExpected: list[TrialSelection]\nGot: str"
        )

    paths = _make_paths(tmp_path)
    mock_openshell_launch(monkeypatch, fail_generation)

    result = _run_experiment(paths.args())

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Expected: list[TrialSelection]" in result.output


def test_cli_rejects_workspace_namespace(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    result = _run_experiment([*paths.args(), "--workspace", "default"])
    assert result.exit_code != 0
    assert "No such option" in result.output
    assert "workspace" in result.output


@pytest.mark.parametrize(
    ("location", "state"),
    [(location, state) for location in ("published", "live") for state in ("orphan", "corrupt", "completed")]
    + [("published", "interrupted")],
)
def test_cli_rejects_checkpoint_before_resolving_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str, state: str
) -> None:
    paths = _make_paths(tmp_path)
    checkpoint_root = paths.experiment if location == "published" else paths.experiment / "openshell-live"
    checkpoint = checkpoint_root / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    if state == "orphan":
        (checkpoint / "candidates").mkdir()
        (checkpoint / "candidates" / "agent-0.json").write_text("{}", encoding="utf-8")
    elif state == "corrupt":
        (checkpoint / "run.json").write_text("{", encoding="utf-8")
    else:
        (checkpoint / "run.json").write_text(
            json.dumps(
                {
                    "id": "saved-run",
                    "agent": "source",
                    "strategy": "evolutionary",
                    "status": "completed" if state == "completed" else "running",
                }
            ),
            encoding="utf-8",
        )
    (checkpoint / "OPTIMIZATION.md").write_text("preserve report", encoding="utf-8")
    calls: list[str] = []

    async def forbidden_resolution(**kwargs):
        calls.append("resolution")
        raise AssertionError("checkpoint validation must run first")

    monkeypatch.setattr(cli, "resolve_experiment_inputs", forbidden_resolution)
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")
    }
    result = _run_experiment(paths.args())
    assert result.exit_code != 0
    assert calls == []
    after = {
        str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")
    }
    assert after == before


@pytest.mark.parametrize("matching_strategy", [True, False])
def test_cli_recovers_completed_live_output_before_environment_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matching_strategy: bool
) -> None:
    paths = _make_paths(tmp_path)
    checkpoint = paths.experiment / "openshell-live" / "eval-and-optimize"
    checkpoint.mkdir(parents=True)
    (checkpoint / "run.json").write_text(
        json.dumps(
            {
                "id": "saved-run",
                "agent": "source",
                "strategy": "evolutionary" if matching_strategy else "other",
                "status": "completed",
                "summary": "saved summary",
            }
        ),
        encoding="utf-8",
    )
    metadata = paths.experiment / "openshell-runtime" / "host" / "launch.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps({"image": "actual-image", "image_id": None, "policy_mode": "strict"}), encoding="utf-8"
    )
    checks = Mock(side_effect=AssertionError("model environment not needed for artifact recovery"))
    monkeypatch.setattr(cli, "check_environment", checks)
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")
    }
    result = _run_experiment(paths.args())
    if matching_strategy:
        assert result.exit_code == 0, result.output
        assert result.output.strip() == "saved summary"
        assert (paths.experiment / "eval-and-optimize" / "run.json").is_file()
    else:
        assert result.exit_code != 0
        assert "uses strategy" in result.output
        after = {
            str(path.relative_to(tmp_path)): path.read_bytes() if path.is_file() else None
            for path in tmp_path.rglob("*")
        }
        assert after == before
    checks.assert_not_called()
