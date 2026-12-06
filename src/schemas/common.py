"""Shared enums and schemas used by all agents."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.config.constants import InputSourceType


def utc_now() -> datetime:
    """Return the current UTC time as a timezone-aware datetime."""

    return datetime.now(UTC)


class AgentStatus(StrEnum):
    """Execution status returned by an individual agent."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    SUCCESS_WITH_WARNINGS = "success_with_warnings"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED_INPUT = "unsupported_input"
    FAILED = "failed"


class WorkflowStatus(StrEnum):
    """Overall status of the accent-analysis workflow."""

    CREATED = "created"
    PROCESSING = "processing"
    REANALYSIS_REQUIRED = "reanalysis_required"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"


class Severity(StrEnum):
    """Severity assigned to warnings and errors."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AgentName(StrEnum):
    """Stable identifiers for the six workflow agents."""

    MEDIA_PROCESSING = "media_processing_agent"
    TRANSCRIPTION = "transcription_agent"
    SPEECH_EVIDENCE = "speech_evidence_agent"
    ACCENT_CLASSIFICATION = "accent_classification_agent"
    VALIDATION = "validation_agent"
    REPORTING = "reporting_agent"


class WarningDetail(BaseModel):
    """Structured non-fatal warning created by an agent."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    code: str = Field(
        min_length=1,
        max_length=100,
    )
    message: str = Field(
        min_length=1,
        max_length=1_000,
    )
    severity: Severity = Severity.WARNING
    agent: AgentName | None = None
    details: dict[str, Any] = Field(
        default_factory=dict,
    )
    created_at: datetime = Field(
        default_factory=utc_now,
    )


class ErrorDetail(BaseModel):
    """Structured error created by an agent or service."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    code: str = Field(
        min_length=1,
        max_length=100,
    )
    message: str = Field(
        min_length=1,
        max_length=2_000,
    )
    severity: Severity = Severity.ERROR
    agent: AgentName | None = None
    recoverable: bool = False
    details: dict[str, Any] = Field(
        default_factory=dict,
    )
    created_at: datetime = Field(
        default_factory=utc_now,
    )


class JobMetadata(BaseModel):
    """Metadata and lifecycle information for one analysis job."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job_id: UUID = Field(
        default_factory=uuid4,
    )
    status: WorkflowStatus = WorkflowStatus.CREATED
    source_type: InputSourceType | None = None
    source_name: str | None = Field(
        default=None,
        max_length=2_048,
    )
    current_agent: AgentName | None = None
    retry_count: int = Field(
        default=0,
        ge=0,
    )
    created_at: datetime = Field(
        default_factory=utc_now,
    )
    updated_at: datetime = Field(
        default_factory=utc_now,
    )

    def touch(self) -> None:
        """Update the modification timestamp."""

        self.updated_at = utc_now()

    def start_agent(
        self,
        agent: AgentName,
    ) -> None:
        """Mark the workflow as processing within an agent."""

        self.current_agent = agent
        self.status = WorkflowStatus.PROCESSING
        self.touch()

    def increment_retry(self) -> None:
        """Increase the controlled reanalysis counter."""

        self.retry_count += 1
        self.touch()