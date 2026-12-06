"""Schemas for Agent 3: Speech Evidence Analysis."""

from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    WarningDetail,
)


class EvidenceType(StrEnum):
    ACOUSTIC = "acoustic"
    PROSODIC = "prosodic"
    TEMPORAL = "temporal"
    LINGUISTIC = "linguistic"
    QUALITY = "quality"
    LIMITATION = "limitation"


class EvidenceStrength(StrEnum):
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    NOT_APPLICABLE = "not_applicable"


class EvidenceReliability(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class EvidenceItem(BaseModel):
    """One traceable observation produced by Agent 3."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    evidence_id: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence_type: EvidenceType

    observation: str = Field(
        min_length=1,
        max_length=2_000,
    )

    strength: EvidenceStrength = EvidenceStrength.NOT_APPLICABLE

    reliability: EvidenceReliability

    source_segment_ids: list[str] = Field(
        default_factory=list,
    )

    start_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    end_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    numeric_value: float | None = None

    unit: str | None = Field(
        default=None,
        max_length=50,
    )

    limitation: str | None = Field(
        default=None,
        max_length=1_000,
    )

    @model_validator(mode="after")
    def validate_timestamps(self) -> Self:
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds <= self.start_seconds
        ):
            raise ValueError(
                "end_seconds must be greater than start_seconds."
            )

        return self


class PitchStatistics(BaseModel):
    mean_hz: float | None = Field(
        default=None,
        gt=0,
    )
    median_hz: float | None = Field(
        default=None,
        gt=0,
    )
    minimum_hz: float | None = Field(
        default=None,
        gt=0,
    )
    maximum_hz: float | None = Field(
        default=None,
        gt=0,
    )
    standard_deviation_hz: float | None = Field(
        default=None,
        ge=0,
    )
    voiced_frame_ratio: float = Field(
        default=0,
        ge=0,
        le=1,
    )


class EnergyStatistics(BaseModel):
    mean_rms: float = Field(
        ge=0,
    )
    median_rms: float = Field(
        ge=0,
    )
    maximum_rms: float = Field(
        ge=0,
    )
    standard_deviation_rms: float = Field(
        ge=0,
    )


class AcousticEvidence(BaseModel):
    """Deterministic measurements from audio and transcript timing."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    audio_path: Path

    total_audio_duration_seconds: float = Field(
        gt=0,
    )

    usable_speech_duration_seconds: float = Field(
        ge=0,
    )

    clean_chunk_count: int = Field(
        ge=0,
    )

    total_word_count: int = Field(
        ge=0,
    )

    speaking_rate_words_per_minute: float = Field(
        ge=0,
    )

    pause_duration_seconds: float = Field(
        ge=0,
    )

    pause_ratio: float = Field(
        ge=0,
        le=1,
    )

    pitch: PitchStatistics

    energy: EnergyStatistics


class LinguisticObservation(BaseModel):
    """A constrained transcript-only observation from Gemini."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    category: str = Field(
        min_length=1,
        max_length=100,
    )

    observation: str = Field(
        min_length=1,
        max_length=1_000,
    )

    quoted_text: str | None = Field(
        default=None,
        max_length=500,
    )

    source_segment_ids: list[str] = Field(
        default_factory=list,
    )

    reliability: EvidenceReliability

    limitation: str | None = Field(
        default=None,
        max_length=500,
    )


class LinguisticEvidence(BaseModel):
    """Structured transcript analysis from Gemini or fallback logic."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    analysis_available: bool

    provider: str = Field(
        default="none",
        max_length=100,
    )

    model_name: str | None = Field(
        default=None,
        max_length=255,
    )

    observations: list[LinguisticObservation] = Field(
        default_factory=list,
    )

    summary: str = Field(
        default="No linguistic observations available.",
        max_length=2_000,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )


class EvidenceQuality(BaseModel):
    quality_label: str = Field(
        max_length=50,
    )

    quality_score: float = Field(
        ge=0,
        le=1,
    )

    sufficient_audio: bool

    sufficient_transcript: bool

    clean_chunk_count: int = Field(
        ge=0,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )


class SpeechEvidenceResult(BaseModel):
    """Final structured output produced by Agent 3."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job_id: UUID

    agent_name: AgentName = AgentName.SPEECH_EVIDENCE

    status: AgentStatus

    acoustic_evidence: AcousticEvidence | None = None

    linguistic_evidence: LinguisticEvidence | None = None

    evidence_items: list[EvidenceItem] = Field(
        default_factory=list,
    )

    evidence_quality: EvidenceQuality | None = None

    warnings: list[WarningDetail] = Field(
        default_factory=list,
    )

    errors: list[ErrorDetail] = Field(
        default_factory=list,
    )

    next_agent: AgentName | None = None

    can_continue: bool = False

    processing_time_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        successful = {
            AgentStatus.SUCCESS,
            AgentStatus.SUCCESS_WITH_WARNINGS,
        }

        if self.status in successful:
            if self.acoustic_evidence is None:
                raise ValueError(
                    "Successful evidence analysis requires acoustic evidence."
                )

            if self.evidence_quality is None:
                raise ValueError(
                    "Successful evidence analysis requires evidence quality."
                )

            if not self.can_continue:
                raise ValueError(
                    "Successful evidence analysis must continue."
                )

            if self.next_agent != AgentName.ACCENT_CLASSIFICATION:
                raise ValueError(
                    "Successful Agent 3 output must route to Agent 4."
                )

            if self.errors:
                raise ValueError(
                    "Successful evidence analysis cannot contain errors."
                )

        if (
            self.status == AgentStatus.SUCCESS_WITH_WARNINGS
            and not self.warnings
        ):
            raise ValueError(
                "SUCCESS_WITH_WARNINGS requires warnings."
            )

        if self.status in {
            AgentStatus.INSUFFICIENT_EVIDENCE,
            AgentStatus.UNSUPPORTED_INPUT,
            AgentStatus.FAILED,
        }:
            if self.can_continue:
                raise ValueError(
                    "Stopping results cannot continue."
                )

            if self.next_agent is not None:
                raise ValueError(
                    "Stopping results cannot specify next_agent."
                )

        if self.status == AgentStatus.FAILED and not self.errors:
            raise ValueError(
                "FAILED requires a structured error."
            )

        return self