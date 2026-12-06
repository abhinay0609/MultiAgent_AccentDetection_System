"""Pydantic schemas for Agent 2: Transcription / Speech-to-Text.

These schemas represent:

- Language detection returned by the ASR model
- Timestamped transcript segments
- Overall transcription-quality measurements
- The final structured result returned by Agent 2

Agent 2 receives the standardized WAV created by Agent 1 and produces
a timestamped English transcript for Agent 3.
"""

from pathlib import Path
from typing import Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    WarningDetail,
)


class LanguageDetection(BaseModel):
    """Language information returned by the transcription model."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    detected_language: str = Field(
        min_length=2,
        max_length=50,
        description=(
            "Language code returned by the ASR model, such as 'en'."
        ),
    )

    language_name: str | None = Field(
        default=None,
        max_length=100,
        description=(
            "Optional readable language name, such as 'English'."
        ),
    )

    language_probability: float = Field(
        ge=0,
        le=1,
        description=(
            "Probability reported by the ASR model for the detected language."
        ),
    )

    expected_language: str = Field(
        default="en",
        min_length=2,
        max_length=50,
        description="Language expected by the project.",
    )

    is_expected_language: bool = Field(
        description=(
            "Whether the detected language matches the expected language."
        ),
    )

    @field_validator(
        "detected_language",
        "expected_language",
    )
    @classmethod
    def normalize_language_code(
        cls,
        value: str,
    ) -> str:
        """Normalize language codes before checking for a match."""

        return value.strip().lower()

    @model_validator(mode="after")
    def validate_language_match(
        self,
    ) -> Self:
        """Ensure the language-match flag agrees with the language codes."""

        calculated_match = (
            self.detected_language
            == self.expected_language
        )

        if self.is_expected_language != calculated_match:
            raise ValueError(
                "is_expected_language is inconsistent with "
                "detected_language and expected_language."
            )

        return self


class TranscriptSegment(BaseModel):
    """One timestamped transcript segment returned by faster-whisper."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
        description="Stable identifier such as TRANS-0001.",
    )

    segment_index: int = Field(
        ge=0,
        description="Zero-based position returned by the ASR model.",
    )

    start_seconds: float = Field(
        ge=0,
    )

    end_seconds: float = Field(
        gt=0,
    )

    duration_seconds: float = Field(
        gt=0,
    )

    text: str = Field(
        min_length=1,
        max_length=10_000,
        description="Transcript text with surrounding whitespace removed.",
    )

    average_log_probability: float | None = Field(
        default=None,
        description=(
            "Average log probability returned by faster-whisper."
        ),
    )

    no_speech_probability: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Probability that the segment contains no speech."
        ),
    )

    compression_ratio: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Compression ratio from Whisper decoding diagnostics."
        ),
    )

    temperature: float | None = Field(
        default=None,
        ge=0,
        description="Whisper decoding temperature used for the segment.",
    )

    word_count: int = Field(
        ge=0,
        description="Number of whitespace-separated words in the segment.",
    )

    low_confidence: bool = Field(
        default=False,
        description=(
            "Whether the segment was flagged by transcription-quality rules."
        ),
    )

    usable: bool = Field(
        default=True,
        description=(
            "Whether Agent 3 may use this segment for evidence analysis."
        ),
    )

    exclusion_reason: str | None = Field(
        default=None,
        max_length=500,
    )

    @model_validator(mode="after")
    def validate_segment(
        self,
    ) -> Self:
        """Validate timestamp, duration, word-count, and usability fields."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "end_seconds must be greater than start_seconds."
            )

        expected_duration = (
            self.end_seconds - self.start_seconds
        )

        if abs(
            self.duration_seconds - expected_duration
        ) > 0.05:
            raise ValueError(
                "duration_seconds must match "
                "end_seconds - start_seconds."
            )

        calculated_word_count = len(
            self.text.split()
        )

        if self.word_count != calculated_word_count:
            raise ValueError(
                "word_count is inconsistent with the transcript text."
            )

        if self.usable and self.exclusion_reason:
            raise ValueError(
                "A usable transcript segment cannot have "
                "an exclusion_reason."
            )

        if not self.usable and not self.exclusion_reason:
            raise ValueError(
                "An unusable transcript segment must include "
                "an exclusion_reason."
            )

        return self


class TranscriptionQuality(BaseModel):
    """Overall quality measurements for one transcription result."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    total_audio_duration_seconds: float = Field(
        ge=0,
    )

    transcribed_duration_seconds: float = Field(
        default=0,
        ge=0,
        description=(
            "Combined duration of transcript segments containing text."
        ),
    )

    transcript_coverage_ratio: float = Field(
        default=0,
        ge=0,
        le=1,
        description=(
            "Transcribed duration divided by total audio duration."
        ),
    )

    segment_count: int = Field(
        default=0,
        ge=0,
    )

    usable_segment_count: int = Field(
        default=0,
        ge=0,
    )

    low_confidence_segment_count: int = Field(
        default=0,
        ge=0,
    )

    excluded_segment_count: int = Field(
        default=0,
        ge=0,
    )

    total_word_count: int = Field(
        default=0,
        ge=0,
    )

    average_segment_log_probability: float | None = Field(
        default=None,
        description=(
            "Mean average-log-probability across available segments."
        ),
    )

    average_no_speech_probability: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    empty_transcript: bool = False

    quality_label: str = Field(
        default="unknown",
        max_length=50,
        description="One of good, moderate, poor, or unknown.",
    )

    quality_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Transparent heuristic transcription-quality score."
        ),
    )

    @model_validator(mode="after")
    def validate_quality_counts(
        self,
    ) -> Self:
        """Validate durations, counts, coverage, and empty-state fields."""

        tolerance_seconds = 0.10

        if (
            self.transcribed_duration_seconds
            > self.total_audio_duration_seconds
            + tolerance_seconds
        ):
            raise ValueError(
                "transcribed_duration_seconds cannot exceed "
                "total_audio_duration_seconds."
            )

        if self.total_audio_duration_seconds > 0:
            calculated_coverage = (
                self.transcribed_duration_seconds
                / self.total_audio_duration_seconds
            )

            if abs(
                self.transcript_coverage_ratio
                - calculated_coverage
            ) > 0.05:
                raise ValueError(
                    "transcript_coverage_ratio is inconsistent with "
                    "the duration measurements."
                )

        if self.usable_segment_count > self.segment_count:
            raise ValueError(
                "usable_segment_count cannot exceed segment_count."
            )

        if self.low_confidence_segment_count > self.segment_count:
            raise ValueError(
                "low_confidence_segment_count cannot exceed segment_count."
            )

        if self.excluded_segment_count > self.segment_count:
            raise ValueError(
                "excluded_segment_count cannot exceed segment_count."
            )

        if self.empty_transcript:
            if self.total_word_count != 0:
                raise ValueError(
                    "An empty transcript must have zero words."
                )

            if self.usable_segment_count != 0:
                raise ValueError(
                    "An empty transcript cannot have usable segments."
                )

        if not self.empty_transcript and self.total_word_count == 0:
            raise ValueError(
                "A non-empty transcript must contain at least one word."
            )

        return self


class TranscriptionResult(BaseModel):
    """Final structured output produced by Agent 2."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    job_id: UUID

    agent_name: AgentName = AgentName.TRANSCRIPTION

    status: AgentStatus

    model_name: str | None = Field(
        default=None,
        max_length=255,
        description="ASR model name, such as small.en.",
    )

    model_device: str | None = Field(
        default=None,
        max_length=50,
        description="Inference device, such as cpu or cuda.",
    )

    compute_type: str | None = Field(
        default=None,
        max_length=50,
        description="Inference precision, such as int8 or float16.",
    )

    input_audio_path: Path | None = Field(
        default=None,
        description="Standardized WAV received from Agent 1.",
    )

    language: LanguageDetection | None = None

    segments: list[TranscriptSegment] = Field(
        default_factory=list,
    )

    raw_transcript: str | None = Field(
        default=None,
        max_length=100_000,
        description=(
            "Transcript assembled directly from ASR segment text."
        ),
    )

    display_transcript: str | None = Field(
        default=None,
        max_length=100_000,
        description=(
            "Readable transcript returned to downstream consumers."
        ),
    )

    transcription_quality: TranscriptionQuality | None = None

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
    def validate_result_state(
        self,
    ) -> Self:
        """Validate successful and stopping Agent 2 results."""

        successful_statuses = {
            AgentStatus.SUCCESS,
            AgentStatus.SUCCESS_WITH_WARNINGS,
        }

        stopping_statuses = {
            AgentStatus.INSUFFICIENT_EVIDENCE,
            AgentStatus.UNSUPPORTED_INPUT,
            AgentStatus.FAILED,
        }

        if self.status in successful_statuses:
            if self.input_audio_path is None:
                raise ValueError(
                    "Successful transcription requires input_audio_path."
                )

            if self.language is None:
                raise ValueError(
                    "Successful transcription requires language detection."
                )

            if not self.language.is_expected_language:
                raise ValueError(
                    "Successful transcription requires the expected language."
                )

            if not self.segments:
                raise ValueError(
                    "Successful transcription requires transcript segments."
                )

            if not self.raw_transcript:
                raise ValueError(
                    "Successful transcription requires raw_transcript."
                )

            if not self.display_transcript:
                raise ValueError(
                    "Successful transcription requires display_transcript."
                )

            if self.transcription_quality is None:
                raise ValueError(
                    "Successful transcription requires "
                    "transcription_quality."
                )

            if self.transcription_quality.empty_transcript:
                raise ValueError(
                    "Successful transcription cannot have an empty transcript."
                )

            if not self.can_continue:
                raise ValueError(
                    "Successful transcription must set can_continue to true."
                )

            if self.next_agent != AgentName.SPEECH_EVIDENCE:
                raise ValueError(
                    "Successful Agent 2 output must route to "
                    "the Speech Evidence Agent."
                )

            if self.errors:
                raise ValueError(
                    "Successful transcription cannot contain errors."
                )

        if (
            self.status == AgentStatus.SUCCESS_WITH_WARNINGS
            and not self.warnings
        ):
            raise ValueError(
                "SUCCESS_WITH_WARNINGS requires at least one warning."
            )

        if self.status in stopping_statuses:
            if self.can_continue:
                raise ValueError(
                    "A stopping status must set can_continue to false."
                )

            if self.next_agent is not None:
                raise ValueError(
                    "A stopping status cannot specify next_agent."
                )

        if self.status == AgentStatus.FAILED and not self.errors:
            raise ValueError(
                "FAILED status requires at least one structured error."
            )

        return self