"""Pydantic schemas for Agent 1: Media / Video Processing.

These schemas define:

- The request accepted by Agent 1
- Original media metadata
- Detected speech segments
- Audio-quality measurements
- The final structured Agent 1 result

Agent 1 accepts either:

1. A local WAV, MP3, or MP4 file
2. A public YouTube URL (currently supported by Agent 1)
"""

from pathlib import Path
from typing import Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    model_validator,
)

from src.config.constants import (
    InputSourceType,
    SupportedURLType,
)
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    WarningDetail,
)


class MediaProcessingRequest(BaseModel):
    """Input request accepted by the Media Processing Agent.

    Exactly one source must be provided:

    - local_file_path for an uploaded or local media file
    - public_url for a publicly accessible media URL
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    job_id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for the analysis job.",
    )

    source_type: InputSourceType = Field(
        description="Indicates whether the input is a local file or public URL.",
    )

    local_file_path: Path | None = Field(
        default=None,
        description="Path to a local WAV, MP3, or MP4 file.",
    )

    public_url: HttpUrl | None = Field(
        default=None,
        description=(
            "Public media URL. YouTube is currently supported; "
            "other public URL types are not yet downloadable."
        ),
    )

    original_filename: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Original user-supplied filename, when available.",
    )

    expected_url_type: SupportedURLType | None = Field(
        default=None,
        description="Optional URL category determined before processing.",
    )

    @model_validator(mode="after")
    def validate_source_configuration(
        self,
    ) -> Self:
        """Ensure the request contains exactly one valid input source."""

        if self.source_type == InputSourceType.LOCAL_FILE:
            if self.local_file_path is None:
                raise ValueError(
                    "local_file_path is required when "
                    "source_type is local_file."
                )

            if self.public_url is not None:
                raise ValueError(
                    "public_url must not be provided when "
                    "source_type is local_file."
                )

            if self.expected_url_type is not None:
                raise ValueError(
                    "expected_url_type is only valid for public URLs."
                )

        elif self.source_type == InputSourceType.PUBLIC_URL:
            if self.public_url is None:
                raise ValueError(
                    "public_url is required when "
                    "source_type is public_url."
                )

            if self.local_file_path is not None:
                raise ValueError(
                    "local_file_path must not be provided when "
                    "source_type is public_url."
                )

        return self

    @property
    def source_value(self) -> str:
        """Return the active input source as a string."""

        if self.source_type == InputSourceType.LOCAL_FILE:
            return str(self.local_file_path)

        return str(self.public_url)


class MediaMetadata(BaseModel):
    """Technical metadata describing the original media input."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    source_type: InputSourceType

    source_name: str = Field(
        min_length=1,
        max_length=2_048,
        description="Filename or public URL used as the input source.",
    )

    url_type: SupportedURLType | None = Field(
        default=None,
        description="Classified URL type for public URL inputs.",
    )

    local_media_path: Path = Field(
        description=(
            "Local path to the uploaded file or downloaded public media."
        ),
    )

    original_filename: str | None = Field(
        default=None,
        max_length=255,
    )

    file_extension: str = Field(
        min_length=1,
        max_length=20,
        description="Normalized file extension including the leading dot.",
    )

    file_size_bytes: int = Field(
        ge=1,
        description="Size of the local media file in bytes.",
    )

    container_format: str | None = Field(
        default=None,
        max_length=100,
        description="Media container reported by ffprobe.",
    )

    duration_seconds: float = Field(
        gt=0,
        description="Total duration of the original media.",
    )

    audio_stream_present: bool = Field(
        description="Whether ffprobe found a usable audio stream.",
    )

    video_stream_present: bool = Field(
        default=False,
        description="Whether the media contains a video stream.",
    )

    audio_codec: str | None = Field(
        default=None,
        max_length=100,
    )

    original_sample_rate_hz: int | None = Field(
        default=None,
        gt=0,
    )

    original_channels: int | None = Field(
        default=None,
        ge=1,
    )

    original_bit_rate: int | None = Field(
        default=None,
        ge=0,
    )

    media_title: str | None = Field(
        default=None,
        max_length=500,
        description="Optional title from downloaded public media.",
    )

    media_uploader: str | None = Field(
        default=None,
        max_length=500,
        description="Optional uploader information from public media.",
    )


class SpeechSegment(BaseModel):
    """One speech interval detected in the standardized audio."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    segment_id: str = Field(
        min_length=1,
        max_length=100,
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

    speech_probability: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Optional speech probability returned by a VAD model."
        ),
    )

    usable: bool = Field(
        default=True,
        description="Whether downstream agents may use this segment.",
    )

    exclusion_reason: str | None = Field(
        default=None,
        max_length=500,
    )

    @model_validator(mode="after")
    def validate_times(
        self,
    ) -> Self:
        """Validate interval ordering and calculated duration."""

        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "end_seconds must be greater than start_seconds."
            )

        expected_duration = (
            self.end_seconds - self.start_seconds
        )

        tolerance_seconds = 0.05

        if (
            abs(
                self.duration_seconds
                - expected_duration
            )
            > tolerance_seconds
        ):
            raise ValueError(
                "duration_seconds must match "
                "end_seconds - start_seconds."
            )

        if self.usable and self.exclusion_reason:
            raise ValueError(
                "A usable segment cannot have an exclusion_reason."
            )

        if not self.usable and not self.exclusion_reason:
            raise ValueError(
                "An unusable segment must include an exclusion_reason."
            )

        return self


class AudioQuality(BaseModel):
    """Audio suitability and quality measurements from Agent 1."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    speech_detected: bool = False

    total_duration_seconds: float = Field(
        ge=0,
    )

    usable_speech_seconds: float = Field(
        default=0,
        ge=0,
    )

    speech_ratio: float = Field(
        default=0,
        ge=0,
        le=1,
        description=(
            "Usable speech duration divided by total audio duration."
        ),
    )

    silence_duration_seconds: float = Field(
        default=0,
        ge=0,
    )

    silence_ratio: float = Field(
        default=0,
        ge=0,
        le=1,
    )

    average_rms_energy: float | None = Field(
        default=None,
        ge=0,
        description="Average root-mean-square audio energy.",
    )

    peak_amplitude: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Peak normalized amplitude.",
    )

    clipping_detected: bool = False

    excessive_silence_detected: bool = False

    possible_multiple_speakers: bool = False

    background_noise_level: str | None = Field(
        default=None,
        max_length=50,
        description=(
            "Prototype label such as low, moderate, high, or unknown."
        ),
    )

    quality_label: str = Field(
        default="unknown",
        max_length=50,
        description=(
            "Overall label such as good, moderate, poor, or unknown."
        ),
    )

    quality_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Optional normalized technical quality score."
        ),
    )

    @model_validator(mode="after")
    def validate_quality_measurements(
        self,
    ) -> Self:
        """Validate relationships between duration measurements."""

        tolerance_seconds = 0.10

        if (
            self.usable_speech_seconds
            > self.total_duration_seconds
            + tolerance_seconds
        ):
            raise ValueError(
                "usable_speech_seconds cannot exceed "
                "total_duration_seconds."
            )

        if (
            self.silence_duration_seconds
            > self.total_duration_seconds
            + tolerance_seconds
        ):
            raise ValueError(
                "silence_duration_seconds cannot exceed "
                "total_duration_seconds."
            )

        if self.total_duration_seconds > 0:
            calculated_speech_ratio = (
                self.usable_speech_seconds
                / self.total_duration_seconds
            )

            if (
                abs(
                    self.speech_ratio
                    - calculated_speech_ratio
                )
                > 0.05
            ):
                raise ValueError(
                    "speech_ratio is inconsistent with "
                    "usable_speech_seconds and total_duration_seconds."
                )

        if self.speech_detected and self.usable_speech_seconds <= 0:
            raise ValueError(
                "usable_speech_seconds must be greater than zero "
                "when speech_detected is true."
            )

        return self


class MediaProcessingResult(BaseModel):
    """Final structured output produced by Agent 1."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job_id: UUID

    agent_name: AgentName = AgentName.MEDIA_PROCESSING

    status: AgentStatus

    metadata: MediaMetadata | None = None

    standardized_audio_path: Path | None = Field(
        default=None,
        description=(
            "Path to the standardized 16 kHz, mono, PCM WAV file."
        ),
    )

    standardized_format: str | None = Field(
        default=None,
        max_length=20,
    )

    standardized_codec: str | None = Field(
        default=None,
        max_length=50,
    )

    standardized_sample_rate_hz: int | None = Field(
        default=None,
        gt=0,
    )

    standardized_channels: int | None = Field(
        default=None,
        ge=1,
    )

    standardized_sample_width_bits: int | None = Field(
        default=None,
        gt=0,
    )

    speech_segments: list[SpeechSegment] = Field(
        default_factory=list,
    )

    audio_quality: AudioQuality | None = None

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
        """Validate consistency between status and output fields."""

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
            if self.metadata is None:
                raise ValueError(
                    "Successful processing requires metadata."
                )

            if self.standardized_audio_path is None:
                raise ValueError(
                    "Successful processing requires "
                    "standardized_audio_path."
                )

            if self.audio_quality is None:
                raise ValueError(
                    "Successful processing requires audio_quality."
                )

            if not self.can_continue:
                raise ValueError(
                    "Successful processing must set can_continue to true."
                )

            if self.next_agent != AgentName.TRANSCRIPTION:
                raise ValueError(
                    "Successful Agent 1 output must route "
                    "to the Transcription Agent."
                )

            if self.errors:
                raise ValueError(
                    "Successful processing cannot contain errors."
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
                "FAILED status requires at least one error."
            )

        return self