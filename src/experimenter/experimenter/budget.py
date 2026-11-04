# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Partial, cumulative accounting captured when validation measurements are saved."""

from collections.abc import Iterable
from datetime import UTC, datetime

from experimenter.entities import DataValue, RunUsage, TrialResult


def budget_checkpoint(trials: Iterable[TrialResult], usage: RunUsage) -> dict[str, DataValue]:
    """Snapshot observed trials and optimizer totals, never inferred missing work.

    Trial IDs deduplicate reused results, while distinct retries count separately.
    Callers exclude held-out tests. Smoke evaluations bypassing the context remain
    outside this account, explicitly: it is not a complete optimization budget.
    """
    unique = {trial.id: trial for trial in trials if trial.id}
    rows: list[dict[str, int | None]] = []
    covered = 0
    for trial in unique.values():
        counts = {
            key: value
            if isinstance(value := trial.metadata.get("n_" + key), int) and not isinstance(value, bool) and value >= 0
            else None
            for key in ("input_tokens", "output_tokens", "cache_tokens")
        }
        covered += counts["input_tokens"] is not None and counts["output_tokens"] is not None
        rows.append(counts)
    # Keep fully covered input/output pairs together: independent subtotals could
    # incorrectly combine input from one trial with output from another.
    known = [row for row in rows if row["input_tokens"] is not None and row["output_tokens"] is not None]
    evaluation: dict[str, DataValue] = {
        "entries": len(unique),
        "covered": covered,
        "input_tokens": sum(row["input_tokens"] or 0 for row in known) if known else None,
        "output_tokens": sum(row["output_tokens"] or 0 for row in known) if known else None,
        "cache_tokens": sum(row["cache_tokens"] or 0 for row in known)
        if known and all(row["cache_tokens"] is not None for row in known)
        else None,
    }
    return {
        "version": 1,
        "captured_at": datetime.now(UTC).isoformat(),
        "coverage": "partial",
        "scope": "context train/validation trials; optimizer observations; excludes held-out tests and unobserved smoke calls",
        "evaluation": evaluation,
        "optimizer_models": usage.model_dump(mode="json")["models"],
    }
