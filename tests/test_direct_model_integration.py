# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in direct endpoint validation with the optimizer's actual NOOA clients."""

import asyncio
import os

import pytest

from experimenter.model_clients import resolve_model_clients


@pytest.mark.integration
@pytest.mark.asyncio
async def test_direct_model_roles_deliver_authenticated_requests() -> None:
    if os.environ.get("EXPERIMENTER_TEST_LIVE_MODELS") != "1":
        pytest.skip("set EXPERIMENTER_TEST_LIVE_MODELS=1 and direct model connection settings")
    clients = await resolve_model_clients()
    try:
        for role in {id(client): client for client in (clients.default, *clients.overrides.values())}.values():
            try:
                result = await asyncio.wait_for(
                    role.acall([{"role": "user", "content": "Reply with exactly OK."}], max_tokens=64),
                    timeout=45,
                )
            except Exception as exc:
                pytest.fail(f"Direct model request failed: {type(exc).__name__}", pytrace=False)
            assert result.content, "the model returned no content"
    finally:
        await clients.aclose()
