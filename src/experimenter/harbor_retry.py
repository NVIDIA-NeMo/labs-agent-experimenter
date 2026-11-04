# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared retry policy for direct Harbor jobs and standard bridge evaluations."""

from harbor.models.job.config import RetryConfig


def default_harbor_retry() -> RetryConfig:
    """Retry transient failures, including agent timeouts, at most twice."""
    excluded = set(RetryConfig().exclude_exceptions or ())
    excluded.discard("AgentTimeoutError")
    return RetryConfig(max_retries=2, exclude_exceptions=excluded)


def harbor_retry_from_config(override: dict[str, object]) -> RetryConfig:
    """Merge partial overrides without restoring Harbor's agent-timeout exclusion."""
    unknown = override.keys() - RetryConfig.model_fields.keys()
    if unknown:
        raise ValueError(f"Unknown Harbor retry fields: {', '.join(sorted(unknown))}")
    return RetryConfig.model_validate({**default_harbor_retry().model_dump(), **override})
