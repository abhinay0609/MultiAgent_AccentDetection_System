"""Schemas for Agent 6: Reporting."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import AgentName, AgentStatus, WarningDetail
from src.schemas.validation import LLMReviewStatus, ValidationDecision

RESPONSIBLE_USE_TEXT = (
    "An accent estimate describes patterns in the analyzed speech; it does "
    "not establish a speaker's identity, nationality, ethnicity, birthplace, "
    "or native language. Do not use this result as the sole basis for a "
    "high-impact decision."
)


class ReportAlternative(BaseModel):
    """Supported classifier candidate shown as an alternative, not a finding."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=100)
    raw_model_score: float = Field(allow_inf_nan=False)


class ReportResult(BaseModel):
    """Structured report and deterministic readable rendering."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    job_id: UUID
    agent_name: AgentName = AgentName.REPORTING
    status: AgentStatus
    validation_decision: ValidationDecision
    validated_accent: str | None = Field(default=None, min_length=1)
    alternatives: list[ReportAlternative] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(min_length=1)
    responsible_use: str = Field(
        default=RESPONSIBLE_USE_TEXT,
        min_length=1,
        max_length=2_000,
    )
    readable_report: str = Field(min_length=1, max_length=10_000)
    llm_review_status: LLMReviewStatus = LLMReviewStatus.NOT_REQUESTED
    llm_wording_suggestion: str | None = Field(
        default=None,
        max_length=5_000,
    )
    warnings: list[WarningDetail] = Field(default_factory=list)
    processing_time_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_report_state(self) -> "ReportResult":
        accepted = self.validation_decision in {
            ValidationDecision.ACCEPT,
            ValidationDecision.ACCEPT_WITH_WARNING,
        }
        if accepted != (self.validated_accent is not None):
            raise ValueError(
                "Only an accepted validation decision may carry a validated "
                "accent label."
            )
        if any(
            alternative.label == self.validated_accent
            for alternative in self.alternatives
        ):
            raise ValueError(
                "The validated accent cannot also be listed as an alternative."
            )
        if (
            self.status == AgentStatus.SUCCESS_WITH_WARNINGS
            and not self.warnings
        ):
            raise ValueError(
                "SUCCESS_WITH_WARNINGS requires at least one warning."
            )
        if self.status not in {
            AgentStatus.SUCCESS,
            AgentStatus.SUCCESS_WITH_WARNINGS,
        }:
            raise ValueError(
                "A generated report must have a successful status."
            )
        return self