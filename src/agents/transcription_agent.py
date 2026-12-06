"""Agent 2: Transcription / Speech-to-Text Agent.

Flow:

Validate Agent 1 output
    -> transcribe standardized WAV
    -> verify detected language
    -> review transcript segments and diagnostics
    -> assess transcription suitability
    -> return TranscriptionResult

Agent 2 does not classify the accent. Successful results are routed to
Agent 3: Speech Evidence Analysis.
"""

from __future__ import annotations

import time
from pathlib import Path
from uuid import UUID

from src.config.settings import Settings, get_settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    Severity,
    WarningDetail,
)
from src.schemas.media import MediaProcessingResult
from src.schemas.transcription import (
    TranscriptionResult,
)
from src.services.transcription_service import (
    ASRModelLoadError,
    InvalidTranscriptionInputError,
    TranscriptionExecutionError,
    TranscriptionService,
    TranscriptionServiceError,
    TranscriptionServiceResult,
)
from src.utils.files import validate_file_exists
from src.utils.logging import (
    get_logger,
    log_agent_event,
)


class TranscriptionAgent:
    """Coordinate transcription and suitability decisions for Agent 2."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        transcription_service: TranscriptionService | None = None,
        minimum_words: int = 3,
        minimum_language_probability: float = 0.50,
        warning_language_probability: float = 0.90,
        minimum_transcribed_duration_seconds: float = 1.0,
    ) -> None:
        self.settings = settings or get_settings()

        self.transcription_service = (
            transcription_service
            or TranscriptionService(
                settings=self.settings
            )
        )

        if minimum_words < 1:
            raise ValueError(
                "minimum_words must be at least one."
            )

        if not (
            0
            <= minimum_language_probability
            <= 1
        ):
            raise ValueError(
                "minimum_language_probability must be between 0 and 1."
            )

        if not (
            0
            <= warning_language_probability
            <= 1
        ):
            raise ValueError(
                "warning_language_probability must be between 0 and 1."
            )

        if (
            warning_language_probability
            < minimum_language_probability
        ):
            raise ValueError(
                "warning_language_probability cannot be below "
                "minimum_language_probability."
            )

        if (
            minimum_transcribed_duration_seconds
            <= 0
        ):
            raise ValueError(
                "minimum_transcribed_duration_seconds must be positive."
            )

        self.minimum_words = minimum_words

        self.minimum_language_probability = (
            minimum_language_probability
        )

        self.warning_language_probability = (
            warning_language_probability
        )

        self.minimum_transcribed_duration_seconds = (
            minimum_transcribed_duration_seconds
        )

        self.logger = get_logger(
            __name__
        )

    def process(
        self,
        media_result: MediaProcessingResult,
    ) -> TranscriptionResult:
        """Transcribe one successful Agent 1 result."""

        started_at = time.perf_counter()

        log_agent_event(
            self.logger,
            message="Transcription processing started.",
            job_id=media_result.job_id,
            agent_name=AgentName.TRANSCRIPTION.value,
            event_name="agent_started",
        )

        input_validation_result = (
            self._validate_media_result(
                media_result
            )
        )

        if input_validation_result is not None:
            return input_validation_result

        audio_path = (
            media_result.standardized_audio_path
        )

        assert audio_path is not None

        try:
            service_result = (
                self.transcription_service
                .transcribe(audio_path)
            )

            result = self._assess_transcription(
                job_id=media_result.job_id,
                service_result=service_result,
                started_at=started_at,
            )

            log_agent_event(
                self.logger,
                message=(
                    "Transcription processing completed "
                    f"with status {result.status.value}."
                ),
                job_id=media_result.job_id,
                agent_name=AgentName.TRANSCRIPTION.value,
                event_name="agent_completed",
            )

            return result

        except InvalidTranscriptionInputError as error:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="INVALID_TRANSCRIPTION_INPUT",
                message=str(error),
                recoverable=True,
                input_audio_path=audio_path,
                started_at=started_at,
            )

        except ASRModelLoadError as error:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.FAILED,
                code="ASR_MODEL_LOAD_FAILURE",
                message=str(error),
                recoverable=True,
                input_audio_path=audio_path,
                started_at=started_at,
            )

        except TranscriptionExecutionError as error:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.FAILED,
                code="ASR_TRANSCRIPTION_FAILURE",
                message=str(error),
                recoverable=True,
                input_audio_path=audio_path,
                started_at=started_at,
            )

        except TranscriptionServiceError as error:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.FAILED,
                code="TRANSCRIPTION_SERVICE_FAILURE",
                message=str(error),
                recoverable=True,
                input_audio_path=audio_path,
                started_at=started_at,
            )

        except Exception as error:
            self.logger.exception(
                "Unexpected Agent 2 failure.",
                extra={
                    "job_id": str(
                        media_result.job_id
                    ),
                    "agent_name": (
                        AgentName.TRANSCRIPTION.value
                    ),
                    "event_name": (
                        "unexpected_failure"
                    ),
                },
            )

            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.FAILED,
                code="UNEXPECTED_TRANSCRIPTION_AGENT_FAILURE",
                message=(
                    "An unexpected transcription error occurred."
                ),
                recoverable=False,
                input_audio_path=audio_path,
                details={
                    "exception_type": (
                        type(error).__name__
                    ),
                },
                started_at=started_at,
            )

    def _validate_media_result(
        self,
        media_result: MediaProcessingResult,
    ) -> TranscriptionResult | None:
        """Validate that Agent 1 approved downstream processing."""

        if not media_result.can_continue:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.INSUFFICIENT_EVIDENCE,
                code="MEDIA_PROCESSING_DID_NOT_CONTINUE",
                message=(
                    "Agent 1 did not approve the media "
                    "for transcription."
                ),
                recoverable=False,
                input_audio_path=(
                    media_result.standardized_audio_path
                ),
                details={
                    "media_status": (
                        media_result.status.value
                    ),
                },
                started_at=time.perf_counter(),
            )

        if (
            media_result.status
            not in {
                AgentStatus.SUCCESS,
                AgentStatus.SUCCESS_WITH_WARNINGS,
            }
        ):
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="INVALID_MEDIA_AGENT_STATUS",
                message=(
                    "Agent 1 result is not in a successful state."
                ),
                recoverable=False,
                input_audio_path=(
                    media_result.standardized_audio_path
                ),
                details={
                    "media_status": (
                        media_result.status.value
                    ),
                },
                started_at=time.perf_counter(),
            )

        if media_result.standardized_audio_path is None:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="STANDARDIZED_AUDIO_MISSING",
                message=(
                    "Agent 1 did not provide a standardized WAV path."
                ),
                recoverable=True,
                input_audio_path=None,
                started_at=time.perf_counter(),
            )

        try:
            audio_path = validate_file_exists(
                media_result.standardized_audio_path
            )
        except (
            FileNotFoundError,
            ValueError,
        ) as error:
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="STANDARDIZED_AUDIO_NOT_FOUND",
                message=str(error),
                recoverable=True,
                input_audio_path=(
                    media_result.standardized_audio_path
                ),
                started_at=time.perf_counter(),
            )

        if audio_path.suffix.lower() != ".wav":
            return self._build_stopping_result(
                job_id=media_result.job_id,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="STANDARDIZED_AUDIO_NOT_WAV",
                message=(
                    "Agent 2 requires standardized WAV audio."
                ),
                recoverable=True,
                input_audio_path=audio_path,
                started_at=time.perf_counter(),
            )

        return None

    def _assess_transcription(
        self,
        *,
        job_id: UUID,
        service_result: TranscriptionServiceResult,
        started_at: float,
    ) -> TranscriptionResult:
        """Convert service output into the Agent 2 decision."""

        warnings = self._build_warnings(
            service_result
        )

        language = service_result.language
        quality = service_result.quality

        if not language.is_expected_language:
            return TranscriptionResult(
                job_id=job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                model_name=(
                    service_result.model_name
                ),
                model_device=(
                    service_result.model_device
                ),
                compute_type=(
                    service_result.compute_type
                ),
                input_audio_path=(
                    service_result.input_audio_path
                ),
                language=language,
                segments=(
                    service_result.segments
                ),
                raw_transcript=(
                    service_result.raw_transcript
                    or None
                ),
                display_transcript=(
                    service_result.display_transcript
                    or None
                ),
                transcription_quality=quality,
                warnings=warnings,
                errors=[],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=(
                    self._elapsed_seconds(
                        started_at
                    )
                ),
            )

        if (
            language.language_probability
            < self.minimum_language_probability
        ):
            warnings.append(
                WarningDetail(
                    code="LOW_LANGUAGE_CONFIDENCE",
                    message=(
                        "The detected English-language probability "
                        f"is {language.language_probability:.2f}, "
                        "below the minimum required value of "
                        f"{self.minimum_language_probability:.2f}."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                    details={
                        "language_probability": (
                            language.language_probability
                        ),
                        "minimum_probability": (
                            self.minimum_language_probability
                        ),
                    },
                )
            )

            return TranscriptionResult(
                job_id=job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                model_name=(
                    service_result.model_name
                ),
                model_device=(
                    service_result.model_device
                ),
                compute_type=(
                    service_result.compute_type
                ),
                input_audio_path=(
                    service_result.input_audio_path
                ),
                language=language,
                segments=(
                    service_result.segments
                ),
                raw_transcript=(
                    service_result.raw_transcript
                    or None
                ),
                display_transcript=(
                    service_result.display_transcript
                    or None
                ),
                transcription_quality=quality,
                warnings=warnings,
                errors=[],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=(
                    self._elapsed_seconds(
                        started_at
                    )
                ),
            )

        if (
            quality.empty_transcript
            or not service_result.display_transcript.strip()
        ):
            warnings.append(
                WarningDetail(
                    code="EMPTY_TRANSCRIPT",
                    message=(
                        "No usable transcript could be generated."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                )
            )

            return TranscriptionResult(
                job_id=job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                model_name=(
                    service_result.model_name
                ),
                model_device=(
                    service_result.model_device
                ),
                compute_type=(
                    service_result.compute_type
                ),
                input_audio_path=(
                    service_result.input_audio_path
                ),
                language=language,
                segments=(
                    service_result.segments
                ),
                raw_transcript=None,
                display_transcript=None,
                transcription_quality=quality,
                warnings=warnings,
                errors=[],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=(
                    self._elapsed_seconds(
                        started_at
                    )
                ),
            )

        if (
            quality.total_word_count
            < self.minimum_words
        ):
            warnings.append(
                WarningDetail(
                    code="TRANSCRIPT_TOO_SHORT",
                    message=(
                        "The transcription contains only "
                        f"{quality.total_word_count} usable word(s); "
                        f"at least {self.minimum_words} are required."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                    details={
                        "word_count": (
                            quality.total_word_count
                        ),
                        "minimum_words": (
                            self.minimum_words
                        ),
                    },
                )
            )

            return TranscriptionResult(
                job_id=job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                model_name=(
                    service_result.model_name
                ),
                model_device=(
                    service_result.model_device
                ),
                compute_type=(
                    service_result.compute_type
                ),
                input_audio_path=(
                    service_result.input_audio_path
                ),
                language=language,
                segments=(
                    service_result.segments
                ),
                raw_transcript=(
                    service_result.raw_transcript
                ),
                display_transcript=(
                    service_result.display_transcript
                ),
                transcription_quality=quality,
                warnings=warnings,
                errors=[],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=(
                    self._elapsed_seconds(
                        started_at
                    )
                ),
            )

        if (
            quality.transcribed_duration_seconds
            < self.minimum_transcribed_duration_seconds
        ):
            warnings.append(
                WarningDetail(
                    code="TRANSCRIBED_DURATION_TOO_SHORT",
                    message=(
                        "The usable transcribed duration is "
                        f"{quality.transcribed_duration_seconds:.2f} "
                        "seconds, below the required "
                        f"{self.minimum_transcribed_duration_seconds:.2f} "
                        "seconds."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                )
            )

            return TranscriptionResult(
                job_id=job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                model_name=(
                    service_result.model_name
                ),
                model_device=(
                    service_result.model_device
                ),
                compute_type=(
                    service_result.compute_type
                ),
                input_audio_path=(
                    service_result.input_audio_path
                ),
                language=language,
                segments=(
                    service_result.segments
                ),
                raw_transcript=(
                    service_result.raw_transcript
                ),
                display_transcript=(
                    service_result.display_transcript
                ),
                transcription_quality=quality,
                warnings=warnings,
                errors=[],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=(
                    self._elapsed_seconds(
                        started_at
                    )
                ),
            )

        status = (
            AgentStatus.SUCCESS_WITH_WARNINGS
            if warnings
            else AgentStatus.SUCCESS
        )

        return TranscriptionResult(
            job_id=job_id,
            status=status,
            model_name=(
                service_result.model_name
            ),
            model_device=(
                service_result.model_device
            ),
            compute_type=(
                service_result.compute_type
            ),
            input_audio_path=(
                service_result.input_audio_path
            ),
            language=language,
            segments=(
                service_result.segments
            ),
            raw_transcript=(
                service_result.raw_transcript
            ),
            display_transcript=(
                service_result.display_transcript
            ),
            transcription_quality=quality,
            warnings=warnings,
            errors=[],
            next_agent=(
                AgentName.SPEECH_EVIDENCE
            ),
            can_continue=True,
            processing_time_seconds=(
                self._elapsed_seconds(
                    started_at
                )
            ),
        )

    def _build_warnings(
        self,
        service_result: TranscriptionServiceResult,
    ) -> list[WarningDetail]:
        """Translate service diagnostics into structured warnings."""

        warnings: list[
            WarningDetail
        ] = []

        language = service_result.language
        quality = service_result.quality

        if not language.is_expected_language:
            warnings.append(
                WarningDetail(
                    code="NON_ENGLISH_SPEECH",
                    message=(
                        "The detected language is "
                        f"'{language.detected_language}', "
                        "but the project requires English speech."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                    details={
                        "detected_language": (
                            language.detected_language
                        ),
                        "expected_language": (
                            language.expected_language
                        ),
                        "language_probability": (
                            language.language_probability
                        ),
                    },
                )
            )

        elif (
            language.language_probability
            < self.warning_language_probability
        ):
            warnings.append(
                WarningDetail(
                    code="MODERATE_LANGUAGE_CONFIDENCE",
                    message=(
                        "English was detected, but the language "
                        f"probability is only "
                        f"{language.language_probability:.2f}."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                )
            )

        if (
            quality.low_confidence_segment_count
            > 0
        ):
            warnings.append(
                WarningDetail(
                    code="LOW_CONFIDENCE_TRANSCRIPT_SEGMENTS",
                    message=(
                        f"{quality.low_confidence_segment_count} "
                        "transcript segment(s) were marked "
                        "as low confidence."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                    details={
                        "low_confidence_segment_count": (
                            quality
                            .low_confidence_segment_count
                        ),
                        "segment_count": (
                            quality.segment_count
                        ),
                    },
                )
            )

        if (
            quality.excluded_segment_count
            > 0
        ):
            warnings.append(
                WarningDetail(
                    code="TRANSCRIPT_SEGMENTS_EXCLUDED",
                    message=(
                        f"{quality.excluded_segment_count} "
                        "transcript segment(s) were excluded "
                        "from downstream evidence analysis."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                )
            )

        if (
            quality.quality_label
            == "moderate"
        ):
            warnings.append(
                WarningDetail(
                    code="MODERATE_TRANSCRIPTION_QUALITY",
                    message=(
                        "The transcription quality was assessed "
                        "as moderate."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                )
            )

        if (
            quality.quality_label
            == "poor"
            and not quality.empty_transcript
        ):
            warnings.append(
                WarningDetail(
                    code="POOR_TRANSCRIPTION_QUALITY",
                    message=(
                        "The transcription contains usable text, "
                        "but its overall quality is poor."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                )
            )

        if (
            quality.transcript_coverage_ratio
            < 0.20
            and not quality.empty_transcript
        ):
            warnings.append(
                WarningDetail(
                    code="LOW_TRANSCRIPT_COVERAGE",
                    message=(
                        "Only a small portion of the audio was "
                        "covered by transcript segments."
                    ),
                    severity=Severity.WARNING,
                    agent=AgentName.TRANSCRIPTION,
                    details={
                        "coverage_ratio": (
                            quality
                            .transcript_coverage_ratio
                        ),
                    },
                )
            )

        return self._deduplicate_warnings(
            warnings
        )

    @staticmethod
    def _deduplicate_warnings(
        warnings: list[WarningDetail],
    ) -> list[WarningDetail]:
        """Keep only the first warning for each warning code."""

        unique: dict[
            str,
            WarningDetail,
        ] = {}

        for warning in warnings:
            unique.setdefault(
                warning.code,
                warning,
            )

        return list(
            unique.values()
        )

    def _build_stopping_result(
        self,
        *,
        job_id: UUID,
        status: AgentStatus,
        code: str,
        message: str,
        recoverable: bool,
        input_audio_path: Path | None,
        started_at: float,
        details: dict | None = None,
    ) -> TranscriptionResult:
        """Create a structured stopping or failure result."""

        error = ErrorDetail(
            code=code,
            message=message,
            severity=Severity.ERROR,
            agent=AgentName.TRANSCRIPTION,
            recoverable=recoverable,
            details=details or {},
        )

        log_agent_event(
            self.logger,
            message=message,
            job_id=job_id,
            agent_name=AgentName.TRANSCRIPTION.value,
            event_name=code.lower(),
        )

        return TranscriptionResult(
            job_id=job_id,
            status=status,
            input_audio_path=(
                input_audio_path
            ),
            warnings=[],
            errors=[error],
            next_agent=None,
            can_continue=False,
            processing_time_seconds=(
                self._elapsed_seconds(
                    started_at
                )
            ),
        )

    @staticmethod
    def _elapsed_seconds(
        started_at: float,
    ) -> float:
        """Return elapsed execution time."""

        return round(
            time.perf_counter()
            - started_at,
            4,
        )