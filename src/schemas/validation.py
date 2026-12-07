"""Schemas for Agent 5: Critic / Validation."""

from enum import StrEnum
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import AgentName, AgentStatus, WarningDetail


class ValidationDecision(StrEnum):
    ACCEPT = "accept"
    ACCEPT_WITH_WARNING = "accept_with_warning"
    AMBIGUOUS = "ambiguous"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    REANALYZE = "reanalyze"
    HUMAN_REVIEW_RECOMMENDED = "human_review_recommended"


class ValidationRule(StrEnum):
    EVIDENCE_SUFFICIENT = "evidence_sufficient"
    INSUFFICIENT_USABLE_SPEECH = "insufficient_usable_speech"
    POOR_AUDIO_QUALITY = "poor_audio_quality"
    SMALL_TOP_TWO_MARGIN = "small_top_two_margin"
    LOW_CHUNK_AGREEMENT = "low_chunk_agreement"
    UNSUPPORTED_LABEL = "unsupported_label"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    UPSTREAM_WARNINGS = "upstream_warnings"
    RETRY_LIMIT = "retry_limit"
    INPUT_MISMATCH = "input_mismatch"


class LLMReviewStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    COMPLETED = "completed"
    UNAVAILABLE = "unavailable"


class ValidationReason(BaseModel):
    """One deterministic rule result with traceable input sources."""

    model_config = ConfigDict(extra="forbid")

    rule: ValidationRule
    message: str = Field(min_length=1, max_length=1_000)
    source_agents: list[AgentName] = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationResult(BaseModel):
    """Final structured output produced by Agent 5."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    job_id: UUID
    agent_name: AgentName = AgentName.VALIDATION
    status: AgentStatus
    decision: ValidationDecision
    predicted_accent: str | None = Field(default=None, min_length=1)
    reasons: list[ValidationReason] = Field(min_length=1)
    warnings: list[WarningDetail] = Field(default_factory=list)
    llm_review_status: LLMReviewStatus = LLMReviewStatus.NOT_REQUESTED
    llm_review_notes: list[str] = Field(default_factory=list)
    wording_suggestion: str | None = Field(default=None, max_length=2_000)
    next_agent: AgentName | None = None
    can_continue: bool = False
    processing_time_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_decision_state(self) -> Self:
        continues = self.decision in {
            ValidationDecision.ACCEPT,
            ValidationDecision.ACCEPT_WITH_WARNING,
            ValidationDecision.AMBIGUOUS,
            ValidationDecision.HUMAN_REVIEW_RECOMMENDED,
        }
        if self.can_continue != continues:
            raise ValueError(
                "can_continue must match the validation decision."
            )
        expected_next_agent = AgentName.REPORTING if continues else None
        if self.next_agent != expected_next_agent:
            raise ValueError(
                "next_agent must match the validation handoff."
            )
        if self.decision in {
            ValidationDecision.ACCEPT,
            ValidationDecision.ACCEPT_WITH_WARNING,
        } and self.predicted_accent is None:
            raise ValueError(
                "Accepted validation decisions require a supported accent label."
            )
        if self.decision not in {
            ValidationDecision.ACCEPT,
            ValidationDecision.ACCEPT_WITH_WARNING,
        } and self.predicted_accent is not None:
            raise ValueError(
                "Non-accepted decisions cannot assign an accent label."
            )
        if (
            self.status == AgentStatus.SUCCESS_WITH_WARNINGS
            and not self.warnings
        ):
            raise ValueError(
                "SUCCESS_WITH_WARNINGS requires at least one warning."
            )
        return self