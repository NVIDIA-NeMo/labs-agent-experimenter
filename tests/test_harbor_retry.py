# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared policy through Harbor's actual trial retry loop."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.models.job.config import RetryConfig
from harbor.models.trial.config import TrialConfig
from harbor.trial.queue import TrialQueue
from harbor.trial.trial import Trial

from experimenter.experimenter.components.evaluator.harbor_native import HarborEvaluatorConfig
from experimenter.harbor_bridge.contracts import BridgeRuntimeConfig
from experimenter.harbor_retry import default_harbor_retry


@pytest.mark.parametrize(
    "override",
    [{}, {"max_retries": 3}, {"max_retries": 0}],
    ids=["shared-default", "explicit-three-retries", "retries-disabled"],
)
def test_direct_and_bridge_resolve_same_policy(override: dict[str, object]) -> None:
    direct = HarborEvaluatorConfig.model_validate({"retry": override})
    bridge = BridgeRuntimeConfig.model_validate({"standard_retry": override})
    assert direct.retry == bridge.standard_retry
    assert direct.retry.max_retries == override.get("max_retries", 2)
    assert direct.retry.exclude_exceptions == RetryConfig().exclude_exceptions - {"AgentTimeoutError"}
    assert direct.retry.include_exceptions is None
    assert HarborEvaluatorConfig().retry == BridgeRuntimeConfig().standard_retry


@pytest.mark.parametrize(
    ("exception", "succeed_on", "expected_runs"),
    [
        ("AgentTimeoutError", None, 3),
        ("AgentTimeoutError", 2, 2),
        ("AgentAuthenticationError", None, 1),
        ("VerifierTimeoutError", None, 1),
        (None, None, 1),
    ],
    ids=[
        "timeout-exhausts-two-retries",
        "timeout-recovers-on-retry",
        "authentication-excluded",
        "verifier-excluded",
        "success",
    ],
)
async def test_harbor_retry_execution(
    exception: str | None,
    succeed_on: int | None,
    expected_runs: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = default_harbor_retry()
    policy.min_wait_sec = 0
    queue = TrialQueue(n_concurrent=1, retry_config=policy)
    runs = 0

    async def run() -> SimpleNamespace:
        nonlocal runs
        runs += 1
        error = None if exception is None or runs == succeed_on else SimpleNamespace(exception_type=exception)
        return SimpleNamespace(exception_info=error)

    trial = SimpleNamespace(run=run, paths=SimpleNamespace(trial_dir=tmp_path / "trial"))
    monkeypatch.setattr(Trial, "create", AsyncMock(return_value=trial))
    monkeypatch.setattr(queue, "_setup_hooks", lambda trial: None)
    await queue._execute_trial_with_retries(TrialConfig.model_construct(trial_name="timeout-test"))
    assert runs == expected_runs


def test_explicit_exclusions_still_take_precedence() -> None:
    config = HarborEvaluatorConfig.model_validate(
        {
            "retry": {
                "include_exceptions": ["AgentTimeoutError"],
                "exclude_exceptions": ["AgentTimeoutError"],
            }
        }
    )
    assert not TrialQueue(1, retry_config=config.retry)._should_retry_exception("AgentTimeoutError")
