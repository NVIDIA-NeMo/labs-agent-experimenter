# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checked data contracts for benchmark trace analysis."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

Severity = Literal["info", "low", "medium", "high", "critical"]
IssueSubject = Literal["analyzed_agent"]
EvidenceBasis = Literal["direct_observation", "experimenter_diagnosis", "mixed"]
EvidenceContentType = Literal[
    "execution_error",
    "execution_output",
    "executed_code",
    "model_response",
    "model_input",
    "unknown",
]

_EVIDENCE_CITATION_PATTERN = re.compile(r"\[\s*\d")


class Evidence(BaseModel):
    """A stable, redacted pointer into a trace."""

    model_config = ConfigDict(extra="forbid")

    trace: str
    session_id: str
    turn_index: int = Field(ge=0)
    location: str
    excerpt: str
    trace_root_agent: str | None = None
    agent_name: str | None = None
    method_name: str | None = None
    parent_session_id: str | None = None
    session_status: str | None = None
    turn_type: str | None = None
    content_type: EvidenceContentType = "unknown"


class ExtractedCandidate(BaseModel):
    """One deterministically extracted trace item before references are assigned."""

    model_config = ConfigDict(extra="forbid")

    occurrences: int = Field(ge=1)
    evidence: Evidence


class TraceCandidate(ExtractedCandidate):
    """One model-facing trace item with a short, run-local reference."""

    model_config = ConfigDict(extra="forbid")

    ref: int = Field(ge=1)
    extractor: str = Field(min_length=1)


class BatchReview(BaseModel):
    """One free-form reviewer handoff and the evidence it received."""

    model_config = ConfigDict(extra="forbid")

    batch: int = Field(ge=1)
    reviewer: str
    evidence_refs: list[int] = Field(min_length=1)
    summary: str | None = None
    error: str | None = None


class FinalReviewInput(BaseModel):
    """Compact final handoff with evidence cited by the batch reviewers."""

    model_config = ConfigDict(extra="forbid")

    analyzed_agent_names: list[str] = Field(min_length=1)
    batch_reviews: list[BatchReview]
    cited_candidates: list[TraceCandidate]


class IssueGroup(BaseModel):
    """One issue pattern produced by the final checked reviewer."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=180)
    category: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    subject: IssueSubject
    evidence_basis: EvidenceBasis
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=1, max_length=1000)
    evidence_refs: set[int] = Field(min_length=1)


class FinalAnalysis(BaseModel):
    """Checked conclusion over all extracted evidence and batch summaries."""

    model_config = ConfigDict(extra="forbid")

    headline: str = Field(min_length=1, max_length=220)
    overall_assessment: str = Field(min_length=1, max_length=3000)
    issues: list[IssueGroup]
    unresolved_refs: set[int]


class Finding(BaseModel):
    """Validated finding persisted in the report."""

    model_config = ConfigDict(extra="forbid")

    id: str
    reviewer: str
    is_issue: bool
    category: str
    subject: IssueSubject | None = None
    evidence_basis: EvidenceBasis | None = None
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    explanation: str
    occurrences: int = Field(ge=1)
    evidence_refs: list[int] = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)


class TraceError(BaseModel):
    """One trace that the deterministic explorer could not read."""

    model_config = ConfigDict(extra="forbid")

    trace: str
    error: str


class TraceOverview(BaseModel):
    """Typed summary collected from the NOOA Trace Explorer."""

    model_config = ConfigDict(extra="forbid")

    trace: str
    bytes: int = Field(ge=0)
    root_agent: str | None = None
    root_method: str | None = None
    session_count: int | None = Field(default=None, ge=0)
    turn_count: int | None = Field(default=None, ge=0)
    runtime_errors: int | None = Field(default=None, ge=0)
    duration_ms: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)


class AnalysisConfiguration(BaseModel):
    """Models and execution settings used for one trace-analysis run."""

    model_config = ConfigDict(extra="forbid")

    batch_model: str
    final_model: str
    concurrency: int = Field(ge=1)
    trace_session_id: str | None


class AnalysisSource(BaseModel):
    """Trace corpus coverage and deterministic exploration failures."""

    model_config = ConfigDict(extra="forbid")

    artifact_name: str
    analyzed_agent_names: list[str] = Field(default_factory=list)
    discovered_trace_count: int = Field(ge=0)
    selected_trace_count: int = Field(ge=0)
    analyzed_trace_count: int = Field(ge=0)
    failed_trace_count: int = Field(ge=0)
    trace_errors: list[TraceError]


class AnalysisCoverage(BaseModel):
    """Candidate accounting across deterministic extraction and model review."""

    model_config = ConfigDict(extra="forbid")

    extracted_candidate_count: int = Field(ge=0)
    model_reviewed_candidate_count: int = Field(ge=0)
    fallback_candidate_count: int = Field(ge=0)
    accounted_candidate_count: int = Field(ge=0)
    omitted_candidate_count: int = Field(ge=0)


class ReviewerSummary(BaseModel):
    """Coverage and failures for one analysis agent."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    candidate_count: int = Field(ge=0)
    successful_batch_count: int | None = Field(default=None, ge=0)
    failed_batch_count: int | None = Field(default=None, ge=0)
    batch_size: int | None = Field(default=None, ge=1)
    errors: list[str]


class AnalysisSummary(BaseModel):
    """Human-facing conclusions and complete candidate disposition counts."""

    model_config = ConfigDict(extra="forbid")

    headline: str
    overall_assessment: str
    notable_finding_ids: list[str]
    finding_count: int = Field(ge=0)
    affected_trace_count: int = Field(ge=0)
    category_counts: dict[str, int]
    subject_counts: dict[IssueSubject, int] = Field(default_factory=dict)
    severity_counts: dict[str, int]
    error_mention_count: int = Field(ge=0)
    candidate_group_count: int = Field(ge=0)
    reviewed_candidate_group_count: int = Field(ge=0)
    non_issue_candidate_group_count: int = Field(ge=0)
    unresolved_candidate_group_count: int = Field(ge=0)
    omitted_candidate_group_count: int = Field(ge=0)


class AgentTiming(BaseModel):
    """Timing for one deterministic extractor and its reviews."""

    model_config = ConfigDict(extra="forbid")

    extraction_seconds: float = Field(ge=0)
    review_seconds: float = Field(ge=0)


class AnalysisTiming(BaseModel):
    """End-to-end trace-analysis phase timings."""

    model_config = ConfigDict(extra="forbid")

    extraction_seconds: float = Field(ge=0)
    review_seconds: float = Field(ge=0)
    final_review_seconds: float = Field(ge=0)
    total_seconds: float = Field(ge=0)
    agents: dict[str, AgentTiming]


class TraceAnalysisReport(BaseModel):
    """Complete checked contract persisted as ``trace_analysis.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    generated_at: str
    status: Literal["completed", "partial"]
    configuration: AnalysisConfiguration
    source: AnalysisSource
    coverage: AnalysisCoverage
    reviewers: list[ReviewerSummary]
    summary: AnalysisSummary
    timing: AnalysisTiming
    trace_overviews: list[TraceOverview]
    evidence_catalog: list[TraceCandidate]
    batch_reviews: list[BatchReview]
    findings: list[Finding]
    unresolved_refs: list[int]
    publication_normalization: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda value: value is None)


class BatchNarrative(BaseModel):
    """Flexible prose handoff produced through NOOA's checked Predict path."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)

    @field_validator("summary")
    @classmethod
    def cites_evidence(cls, summary: str) -> str:
        """Reject generic validation prose before it can become a trusted handoff."""
        if not _EVIDENCE_CITATION_PATTERN.search(summary):
            raise ValueError("summary must cite at least one numeric evidence reference such as [12]")
        return summary
