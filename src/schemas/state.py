"""Typed state carried across the LangGraph workflow."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.classification import AccentClassificationResult
from src.schemas.common import (
    ErrorDetail,
    JobMetadata,
    WarningDetail,
    utc_now,
)
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.media import MediaProcessingRequest, MediaProcessingResult
from src.schemas.report import ReportResult
from src.schemas.transcription import TranscriptionResult
from src.schemas.validation import ValidationResult


class AccentAnalysisState(BaseModel):
    """Complete state carried across the six-agent workflow."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job: JobMetadata = Field(
        default_factory=JobMetadata,
    )

    media_request: MediaProcessingRequest | None = None
    input_source: str | None = None
    input_type: str | None = None

    media_result: MediaProcessingResult | None = None
    transcription_result: TranscriptionResult | None = None
    evidence_result: SpeechEvidenceResult | None = None
    classification_result: AccentClassificationResult | None = None
    validation_result: ValidationResult | None = None
    report_result: ReportResult | None = None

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