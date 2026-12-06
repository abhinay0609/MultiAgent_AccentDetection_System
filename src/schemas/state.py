"""Shared workflow-state skeleton for future LangGraph orchestration."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import (
    ErrorDetail,
    JobMetadata,
    WarningDetail,
    utc_now,
)


class AccentAnalysisState(BaseModel):
    """Complete state carried across the six-agent workflow."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job: JobMetadata = Field(
        default_factory=JobMetadata,
    )

    input_source: str | None = None
    input_type: str | None = None

    media_result: dict[str, Any] | None = None
    transcription_result: dict[str, Any] | None = None
    evidence_result: dict[str, Any] | None = None
    classification_result: dict[str, Any] | None = None
    validation_result: dict[str, Any] | None = None
    report_result: dict[str, Any] | None = None

    warnings: list[WarningDetail] = Field(
        default_factory=list,
    )
    errors: list[ErrorDetail] = Field(
        default_factory=list,
    )
    audit_log: list[dict[str, Any]] = Field(
        default_factory=list,
    )

    def add_warning(
        self,
        warning: WarningDetail,
    ) -> None:
        """Append a warning and update the job timestamp."""

        self.warnings.append(warning)
        self.job.touch()

    def add_error(
        self,
        error: ErrorDetail,
    ) -> None:
        """Append an error and update the job timestamp."""

        self.errors.append(error)
        self.job.touch()

    def add_audit_event(
        self,
        event_name: str,
        *,
        agent_name: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Append a structured event to the in-memory audit trail."""

        if not event_name.strip():
            raise ValueError(
                "event_name cannot be empty."
            )

        event = {
            "event_name": event_name.strip(),
            "agent_name": agent_name,
            "timestamp": utc_now().isoformat(),
            "details": details or {},
        }

        self.audit_log.append(event)
        self.job.touch()

    @property
    def has_errors(self) -> bool:
        """Return True when at least one error is present."""

        return bool(self.errors)

    @property
    def has_warnings(self) -> bool:
        """Return True when at least one warning is present."""

        return bool(self.warnings)