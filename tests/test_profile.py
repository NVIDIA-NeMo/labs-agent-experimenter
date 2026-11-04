# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import Mock

import pytest

from experimenter import profile as profile_module
from experimenter.profile import PROFILE_FILENAME, AgentProfile, ProfileError, load_profile

MINIMAL = """\
agent: flight-planner
datasets:
  train: ./evals/train
  validation: ./evals/val
"""

SHARED_PROFILE_FIXTURE = """\
agent: flight-planner
datasets:
  train: ./evals/train
  validation: ./evals/validation
experiment_config:
  optimization:
    rounds: 2
framework_skills: [./skills]
ethos: ./ETHOS.md
"""


def write_profile(tmp_path: Path, text: str = MINIMAL) -> Path:
    p = tmp_path / PROFILE_FILENAME
    p.write_text(text, encoding="utf-8")
    return p


def test_load_profile_delegates_to_shared_model_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = write_profile(tmp_path)
    expected = AgentProfile(
        agent="delegated",
        datasets={"train": "train", "validation": "validation"},
        profile_dir=tmp_path,
    )
    loader = Mock(return_value=expected)
    monkeypatch.setattr(profile_module, "load_profile_model", loader)

    assert load_profile(path) is expected
    loader.assert_called_once_with(path, AgentProfile)


def test_load_minimal_profile_defaults(tmp_path: Path) -> None:
    profile = load_profile(write_profile(tmp_path))
    assert profile.agent == "flight-planner"
    assert profile.agent_source == "."
    assert profile.ethos is None
    assert profile.experiment_config is None
    assert profile.framework_skills == []
    assert profile.codex is None
    assert profile.profile_dir == tmp_path.resolve()
    assert profile.datasets.allowed_hosts == []


def test_the_codex_section_is_validated_with_the_profile(tmp_path: Path) -> None:
    profile = load_profile(write_profile(tmp_path, MINIMAL + "codex:\n  max_evaluations: 20\n"))
    assert profile.codex is not None and profile.codex.max_evaluations == 20

    with pytest.raises(ProfileError, match="max_rounds"):
        load_profile(write_profile(tmp_path, MINIMAL + "codex:\n  max_rounds: 2\n"))


def test_profile_rejects_workspace_namespace(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="workspace"):
        load_profile(write_profile(tmp_path, MINIMAL + "workspace: default\n"))


def test_profile_accepts_explicit_runtime_network_allowlist(tmp_path: Path) -> None:
    profile = load_profile(
        write_profile(
            tmp_path,
            MINIMAL + "  allowed_hosts: [inference.example.com]\n",
        )
    )

    assert profile.datasets.allowed_hosts == ["inference.example.com"]


def test_missing_required_field_names_it(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="datasets"):
        load_profile(write_profile(tmp_path, "agent: a\n"))


def test_unknown_key_raises_shared_profile_error(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="task_templte") as exc_info:
        load_profile(write_profile(tmp_path, MINIMAL + "task_templte: typo\n"))

    assert type(exc_info.value) is ProfileError


def test_profile_dir_is_reserved_for_loader_injection(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="'profile_dir' is reserved"):
        load_profile(write_profile(tmp_path, MINIMAL + "profile_dir: elsewhere\n"))


def test_experiment_config_inline_and_path(tmp_path: Path) -> None:
    inline = load_profile(write_profile(tmp_path, MINIMAL + "experiment_config:\n  max_rounds: 2\n"))
    assert inline.experiment_config == {"max_rounds": 2}
    as_path = load_profile(write_profile(tmp_path, MINIMAL + "experiment_config: ./experiment.yaml\n"))
    assert as_path.experiment_config == "./experiment.yaml"


def test_full_profile_matches_shared_contract_shape(tmp_path: Path) -> None:
    profile = load_profile(write_profile(tmp_path, SHARED_PROFILE_FIXTURE))

    assert profile.agent == "flight-planner"
    assert profile.ethos == "./ETHOS.md"
