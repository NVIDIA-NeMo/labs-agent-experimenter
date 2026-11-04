# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
from pathlib import Path
from typing import cast

import pytest
from doubles import make_candidate
from nooa.agentdoc import doc, pformat
from nooa.agentdoc.visibility import filter_mro_module_globals
from nooa.errors import GenerationError
from nooa.tools import Match, ShellResult, ShellTools
from nooa.tools._results import StreamDone
from nooa.unifiedllm import CompletionClient, FakeLLMClient, LLMResponse, ToolCall

from experimenter.experimenter.components.coder import CodeEditBuilder, CodeEditBuilderConfig
from experimenter.experimenter.components.holdout_utils import BLOCKED_MESSAGE
from experimenter.experimenter.components.models import EvolutionTree
from experimenter.experimenter.components.tools import GuardedShellTools
from experimenter.model_clients import (
    ConfiguredModelClients,
    ConfiguredModelRefs,
    ModelConnection,
    activate_model_clients,
)


def _exec_response(code: str) -> LLMResponse:
    """A scripted LLM turn that drives CodeAct's ``execute_python`` tool with ``code``."""
    return LLMResponse(
        raw_response=None,
        finish_reason="tool_calls",
        parts=(ToolCall(id="call_exec", name="execute_python", arguments=json.dumps({"code": code})),),
    )


async def test_guarded_shell_tools_runs_allowed_commands(tmp_path):
    shell = GuardedShellTools(cwd=tmp_path)
    try:
        result = await shell.run("python -", stdin="print('allowed')")
    finally:
        await shell.close()

    assert result.stdout.strip() == "allowed"
    assert result.returncode == 0
    assert result.success


@pytest.mark.parametrize("streaming", [False, True])
async def test_guarded_shell_tools_per_command_directory(tmp_path: Path, streaming: bool) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    shell = GuardedShellTools(cwd=tmp_path)
    try:
        if streaming:
            events = [event async for event in shell.run_stream("cat", stdin="allowed", cwd=allowed, timeout=None)]
            assert any(getattr(event, "text", "") == "allowed" for event in events)
            blocked = [event async for event in shell.run_stream("pwd", cwd="dataset/validation")]
            assert blocked[0].text == BLOCKED_MESSAGE
            assert blocked[-1].returncode == 1
        else:
            result = await shell.run("pwd", cwd=allowed, timeout=None)
            assert result.stdout.strip() == str(allowed)
            assert (await shell.run("pwd")).stdout.strip() == str(tmp_path)
            blocked_result = await shell.run("pwd", cwd="dataset/validation")
            assert blocked_result.stderr == BLOCKED_MESSAGE
            assert blocked_result.returncode == 1
    finally:
        await shell.close()


@pytest.mark.parametrize(
    "path",
    (
        "dataset/validation/secret",
        "/workspace/experimenter/input/input/datasets/validation/secret",
    ),
)
async def test_guarded_shell_tools_returns_failure_for_blocked_paths(tmp_path, path: str):
    shell = GuardedShellTools(cwd=tmp_path)
    try:
        result = await shell.run(f"cat {path}")
    finally:
        await shell.close()

    assert isinstance(result, ShellResult)
    assert result.stdout == ""
    assert result.stderr == BLOCKED_MESSAGE
    assert result.returncode == 1
    assert not result.success
    assert "held-out" not in result.stderr.lower()
    assert "validation" not in result.stderr.lower()


async def test_guarded_shell_tools_blocks_restricted_file_operations(tmp_path: Path) -> None:
    protected_path = "dataset/validation/secret.txt"
    protected_file = tmp_path / protected_path
    protected_file.parent.mkdir(parents=True)
    protected_file.write_text("secret\n", encoding="utf-8")
    shell = GuardedShellTools(cwd=tmp_path)

    try:
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.read(protected_path)
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.replace(protected_path, "secret", "changed")
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.replace(
                Match(protected_path, 1, 1, "secret\n", resolved_path=protected_file),
                "changed\n",
            )
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.write_file(protected_path, "changed\n")
    finally:
        await shell.close()

    assert protected_file.read_text(encoding="utf-8") == "secret\n"


async def test_guarded_shell_tools_blocks_openshell_validation_file_operations(tmp_path: Path) -> None:
    protected_path = (
        tmp_path / "workspace" / "experimenter" / "input" / "input" / "datasets" / "validation" / "secret.txt"
    )
    protected_path.parent.mkdir(parents=True)
    protected_path.write_text("secret\n", encoding="utf-8")
    shell = GuardedShellTools(cwd=tmp_path)

    try:
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.read(str(protected_path))
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.replace(str(protected_path), "secret", "changed")
        with pytest.raises(FileNotFoundError, match=BLOCKED_MESSAGE):
            await shell.write_file(str(protected_path), "changed\n")
    finally:
        await shell.close()

    assert protected_path.read_text(encoding="utf-8") == "secret\n"


async def test_guarded_shell_tools_streams_missing_path_error_for_blocked_commands(tmp_path: Path) -> None:
    shell = GuardedShellTools(cwd=tmp_path)
    try:
        events = [event async for event in shell.run_stream("cat dataset/validation/secret")]
    finally:
        await shell.close()

    assert events[0].kind == "stderr"
    assert events[0].text == BLOCKED_MESSAGE
    assert isinstance(events[-1], StreamDone)
    assert events[-1].returncode == 1


def test_evolution_tree_rejects_paths_outside_candidate_root(tmp_path: Path) -> None:
    candidate_root = tmp_path / "candidates"
    agent = candidate_root / "agent-0"
    agent.mkdir(parents=True)
    (agent / "main.py").write_text("safe", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("held out", encoding="utf-8")
    candidate = make_candidate(artifact=agent.as_uri())
    tree = EvolutionTree.from_candidates([candidate])

    assert tree.read_candidate_file("agent-0", "main.py") == "safe"
    with pytest.raises(ValueError, match="escapes permitted root"):
        tree.read_candidate_file("agent-0", "../../secret.txt")
    with pytest.raises(ValueError, match="Candidate label"):
        tree.read_candidate_file("../../secret", "secret.txt")


def test_evolution_tree_does_not_list_symlinks_outside_candidate(tmp_path: Path) -> None:
    candidate_root = tmp_path / "candidates"
    agent = candidate_root / "agent-0"
    agent.mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("held out", encoding="utf-8")
    (agent / "escape").symlink_to(secret)

    candidate = make_candidate(artifact=agent.as_uri())
    assert EvolutionTree.from_candidates([candidate]).list_candidate_files("agent-0") == []


@pytest.mark.parametrize(
    "agent_relative_path",
    ["eval-and-optimize/agents/agent-0", "agents/agent-0"],
    ids=["local-layout", "openshell-layout"],
)
def test_evolution_tree_resolves_candidate_artifact_in_both_layouts(tmp_path: Path, agent_relative_path: str) -> None:
    agent_dir = tmp_path / agent_relative_path
    agent_dir.mkdir(parents=True)
    (agent_dir / "agent.py").write_text("source", encoding="utf-8")
    candidate = make_candidate(artifact=agent_dir.as_uri())
    tree = EvolutionTree.from_candidates([candidate])
    assert tree.nodes[candidate.label].candidate is candidate
    assert tree.candidate_path(candidate.label) == agent_dir
    assert tree.list_candidate_files(candidate.label) == ["agent.py"]
    assert tree.read_candidate_file(candidate.label, "agent.py") == "source"


def test_evolution_tree_handles_missing_and_unreadable_candidate_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    tree = EvolutionTree.from_candidates([make_candidate(artifact=missing.as_uri())])

    assert tree.list_candidate_files("agent-0") == []
    assert tree.read_candidate_file("agent-0", "agent.py") == ""
    with pytest.raises(FileNotFoundError, match="No candidate"):
        tree.candidate_path("agent-1")

    missing.mkdir()
    (missing / "binary.py").write_bytes(b"\xff")
    assert tree.read_candidate_file("agent-0", "binary.py") == ""
    assert tree.read_candidate_file("agent-0", ".") == ""


def test_evolution_tree_limits_candidate_reads_and_rejects_escaping_links(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent-0"
    agent_dir.mkdir()
    (agent_dir / "long.py").write_text("abcdef", encoding="utf-8")
    secret = tmp_path / "secret.py"
    secret.write_text("secret", encoding="utf-8")
    (agent_dir / "escape.py").symlink_to(secret)
    tree = EvolutionTree.from_candidates([make_candidate(artifact=agent_dir.as_uri())])

    assert tree.read_candidate_file("agent-0", "long.py", limit=3) == "abc... [truncated, 6 chars total]"
    assert tree.read_candidate_file("agent-0", "long.py", limit=None) == "abcdef"
    with pytest.raises(ValueError, match="escapes permitted root"):
        tree.read_candidate_file("agent-0", "escape.py")


def test_evolution_tree_rejects_discarded_candidate_artifacts(tmp_path: Path) -> None:
    candidate = make_candidate(artifact=tmp_path.as_uri())
    candidate.discarded = True
    tree = EvolutionTree.from_candidates([candidate])

    with pytest.raises(FileNotFoundError, match="No candidate"):
        tree.candidate_path(candidate.label)


def test_coder_hides_skill_registry_that_can_replace_guarded_shell(tmp_path):
    nooa_skill = Path(__file__).resolve().parents[2] / "framework-skills" / "nooa"
    coder = CodeEditBuilder(workspace=tmp_path, framework_skills_dirs=[nooa_skill])

    rendered = pformat(coder)

    assert "skills=SkillRegistry" not in rendered
    assert "shell=ShellTools" in rendered
    assert "nooa=Nooa" in rendered


def test_guarded_shell_tools_documentation_is_an_agent_facing_contract() -> None:
    rendered = doc(GuardedShellTools)
    base_class_doc = inspect.getdoc(ShellTools)
    guarded_class_doc = inspect.getdoc(GuardedShellTools)
    base_run_doc = inspect.getdoc(ShellTools.run)
    guarded_run_doc = inspect.getdoc(GuardedShellTools.run)

    assert base_class_doc is not None
    assert guarded_class_doc is not None
    assert guarded_class_doc.startswith(base_class_doc)
    assert base_run_doc is not None
    assert guarded_run_doc is not None
    assert guarded_run_doc.startswith(base_run_doc)

    for guidance in (
        "Always use these four methods",
        "run(command, stdin=, timeout=, cwd=)",
        "read(path, lines=)",
        "replace(match_or_path, ...)",
        "write_file(path, content)",
        "r.matches",
        "pass the payload as ``stdin=``",
    ):
        assert guidance in rendered

    assert "``run()`` rejects restricted commands" in rendered
    assert "returns an unsuccessful ``ShellResult``" in rendered

    rendered_lower = rendered.lower()
    for internal_guidance in (
        "tripwire",
        "bypass",
        "globs",
        "shell variables",
        "chokepoint",
        "datasettool",
        "ground truth",
        "held-out",
        "validation",
    ):
        assert internal_guidance not in rendered_lower


def test_coder_hides_orchestration_from_generated_code(tmp_path: Path) -> None:
    coder = CodeEditBuilder(workspace=tmp_path)

    rendered = doc(type(coder))
    coder_contract = rendered.split("## Referenced Types", maxsplit=1)[0]

    for field_name in ("role", "name", "config_type", "accepts", "skills"):
        assert f"    {field_name}:" not in coder_contract
    for method_name in (
        "describe",
        "build",
        "optimize_subproblem",
        "create_architecture_doc",
        "wire_up_change",
        "run_pyright",
    ):
        assert f"def {method_name}(" not in coder_contract

    for method_name in (
        "list_available_models",
        "apply_change",
    ):
        assert f"def {method_name}(" in coder_contract


def test_coder_execution_globals_hide_component_plumbing() -> None:
    visible = set(filter_mro_module_globals(CodeEditBuilder))

    assert {"ast", "json", "re", "Counter", "Path", "CodeChange", "Dataset", "Evaluator"} <= visible
    assert {
        "ArchitectureSkill",
        "BuilderContext",
        "CODE_CHANGE",
        "CodeActConfig",
        "Component",
        "SkillRegistry",
        "TokenBudgetSummarizer",
        "entry_points",
        "get_component",
        "load_plugins",
        "registered",
        "resolve",
        "roles",
        "validated_config",
    }.isdisjoint(visible)


def test_coder_uses_default_model_for_architecture_docs(tmp_path: Path) -> None:
    default = cast(CompletionClient, FakeLLMClient())
    clients = ConfiguredModelClients(
        default=default,
        refs=ConfiguredModelRefs(
            default=ModelConnection(model="quality", endpoint="https://models.example/v1"),
        ),
    )

    with activate_model_clients(clients):
        coder = CodeEditBuilder(workspace=tmp_path)

    assert coder.llm is default
    override = coder._create_architecture_doc._strategy_llm
    assert override is None or override(coder) is default


async def test_architecture_doc_stops_at_the_configured_iteration_limit(tmp_path: Path) -> None:
    """The configured limit, not the one fixed on the @strategy decorator, must bound the run."""
    assert CodeEditBuilderConfig().max_architecture_doc_iterations == 100, "the documented default"

    # Each scripted turn runs a no-op cell instead of returning a result, so the only way
    # out is exhausting the limit. A turn past the limit would report a larger count.
    never_finishes = FakeLLMClient(scripted_responses=[_exec_response("x = 1") for _ in range(4)])
    builder = CodeEditBuilder(
        workspace=tmp_path, llm=never_finishes, config=CodeEditBuilderConfig(max_architecture_doc_iterations=3)
    )

    with pytest.raises(GenerationError, match=r"after 3 iterations \(max_iterations=3\)"):
        await builder.create_architecture_doc(tmp_path)


async def test_coder_lists_agent_mutation_models_from_catalog(tmp_path: Path) -> None:
    catalog = tmp_path / "models.yaml"
    catalog.write_text(
        """\
default_endpoint: https://models.example/v1
default_api_key_env: EXAMPLE_API_KEY
id_field: model_id
models:
  - model_id: provider/quality
    provider: Example
    range: quality
    notes: Quality model.
  - model_id: provider/fast
    provider: Example
    range: fast
    notes: Fast model.
""",
        encoding="utf-8",
    )
    coder = CodeEditBuilder(workspace=tmp_path, config=CodeEditBuilderConfig(model_catalog_path=catalog))

    assert await coder.list_available_models() == ["provider/quality", "provider/fast"]
