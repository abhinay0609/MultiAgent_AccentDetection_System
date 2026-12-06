"""Agent 1: Media / Video Processing Agent.

Flow:

Validate request
    -> inspect local media
    -> standardize as 16 kHz mono PCM WAV
    -> detect active speech
    -> assess suitability
    -> return MediaProcessingResult

Supported inputs in this version:

- Local WAV
- Local MP3
- Local MP4
- YouTube public URLs (audio is downloaded as MP3)

Agent 1 does not perform transcription or accent classification.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from src.config.constants import (
    STANDARD_AUDIO_CODEC,
    STANDARD_AUDIO_FORMAT,
    InputSourceType,
)
from src.config.settings import Settings, get_settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    Severity,
    WarningDetail,
)
from src.schemas.media import (
    MediaMetadata,
    MediaProcessingRequest,
    MediaProcessingResult,
)
from src.services.ffmpeg_service import (
    AudioConversionResult,
    FFmpegService,
    FFmpegServiceError,
    MediaProbeResult,
)
from src.services.public_url_download_service import (
    PublicURLDownloadError,
    PublicURLDownloadResult,
    PublicURLDownloadService,
    UnsupportedPublicURLTypeError,
)
from src.services.vad_service import (
    VADResult,
    VADService,
    VADServiceError,
)
from src.utils.files import (
    classify_public_url,
    get_file_extension,
    sanitize_filename,
    validate_file_exists,
    validate_file_size,
    validate_supported_input,
)
from src.utils.job_paths import (
    JobPathManager,
    JobPaths,
)
from src.utils.logging import (
    get_logger,
    log_agent_event,
)


class MediaProcessingAgent:
    """Coordinate local media preparation for downstream agents."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        ffmpeg_service: FFmpegService | None = None,
        vad_service: VADService | None = None,
        public_url_download_service: (
            PublicURLDownloadService | None
        ) = None,
        job_path_manager: JobPathManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.ffmpeg_service = (
            ffmpeg_service
            or FFmpegService(
                settings=self.settings
            )
        )

        self.vad_service = (
            vad_service
            or VADService(
                settings=self.settings
            )
        )

        self.public_url_download_service = (
            public_url_download_service
            or PublicURLDownloadService(
                settings=self.settings
            )
        )

        self.job_path_manager = (
            job_path_manager
            or JobPathManager(
                self.settings.jobs_directory
            )
        )

        self.logger = get_logger(
            __name__
        )

    def process(
        self,
        request: MediaProcessingRequest,
    ) -> MediaProcessingResult:
        """Process one media request and return a structured result."""

        started_at = time.perf_counter()

        log_agent_event(
            self.logger,
            message="Media processing started.",
            job_id=request.job_id,
            agent_name=AgentName.MEDIA_PROCESSING.value,
            event_name="agent_started",
        )

        try:
            if (
                request.source_type
                == InputSourceType.PUBLIC_URL
                and not self.settings.enable_public_urls
            ):
                return self._build_error_result(
                    request=request,
                    status=AgentStatus.UNSUPPORTED_INPUT,
                    code="PUBLIC_URL_DISABLED",
                    message=(
                        "Public URL processing is disabled by configuration."
                    ),
                    recoverable=True,
                    started_at=started_at,
                )

            job_paths = (
                self.job_path_manager
                .create_job_paths(
                    request.job_id
                )
            )

            download_result: (
                PublicURLDownloadResult | None
            ) = None
            if (
                request.source_type
                == InputSourceType.PUBLIC_URL
            ):
                download_result = (
                    self.public_url_download_service.download(
                        request.source_value,
                        job_paths.download,
                    )
                )
                local_input_path = (
                    download_result.audio_path
                )
            else:
                local_input_path = (
                    self._validate_local_request(
                        request
                    )
                )

            copied_input_path = (
                self._copy_input_to_job(
                    source_path=local_input_path,
                    request=request,
                    job_paths=job_paths,
                )
            )

            input_probe = (
                self.ffmpeg_service
                .inspect_media(
                    copied_input_path
                )
            )

            standardized_audio_path = (
                job_paths.working
                / "standardized_audio.wav"
            )

            conversion_result = (
                self.ffmpeg_service
                .convert_to_standard_wav(
                    input_path=(
                        copied_input_path
                    ),
                    output_path=(
                        standardized_audio_path
                    ),
                    overwrite=True,
                )
            )

            vad_result = (
                self.vad_service.analyze(
                    standardized_audio_path
                )
            )

            warnings = (
                self._build_quality_warnings(
                    vad_result
                )
            )

            suitability_result = (
                self._assess_suitability(
                    request=request,
                    input_probe=input_probe,
                    conversion_result=(
                        conversion_result
                    ),
                    vad_result=vad_result,
                    warnings=warnings,
                    started_at=started_at,
                    media_title=(
                        download_result.title
                        if download_result
                        else None
                    ),
                    media_uploader=(
                        download_result.uploader
                        if download_result
                        else None
                    ),
                )
            )

            log_agent_event(
                self.logger,
                message=(
                    "Media processing completed "
                    f"with status "
                    f"{suitability_result.status.value}."
                ),
                job_id=request.job_id,
                agent_name=(
                    AgentName.MEDIA_PROCESSING.value
                ),
                event_name="agent_completed",
            )

            return suitability_result

        except UnsupportedPublicURLTypeError as error:
            return self._build_error_result(
                request=request,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="UNSUPPORTED_PUBLIC_URL_TYPE",
                message=str(error),
                recoverable=True,
                started_at=started_at,
            )

        except PublicURLDownloadError as error:
            return self._build_error_result(
                request=request,
                status=AgentStatus.FAILED,
                code="PUBLIC_URL_DOWNLOAD_FAILURE",
                message=str(error),
                recoverable=True,
                started_at=started_at,
            )

        except (
            FileNotFoundError,
            ValueError,
        ) as error:
            return self._build_error_result(
                request=request,
                status=AgentStatus.UNSUPPORTED_INPUT,
                code="INVALID_MEDIA_INPUT",
                message=str(error),
                recoverable=True,
                started_at=started_at,
            )

        except FFmpegServiceError as error:
            return self._build_error_result(
                request=request,
                status=AgentStatus.FAILED,
                code="MEDIA_PROCESSING_FAILURE",
                message=str(error),
                recoverable=True,
                started_at=started_at,
            )

        except VADServiceError as error:
            return self._build_error_result(
                request=request,
                status=AgentStatus.FAILED,
                code="SPEECH_DETECTION_FAILURE",
                message=str(error),
                recoverable=True,
                started_at=started_at,
            )

        except Exception as error:
            self.logger.exception(
                "Unexpected Agent 1 failure.",
                extra={
                    "job_id": str(
                        request.job_id
                    ),
                    "agent_name": (
                        AgentName
                        .MEDIA_PROCESSING
                        .value
                    ),
                    "event_name": (
                        "unexpected_failure"
                    ),
                },
            )

            return self._build_error_result(
                request=request,
                status=AgentStatus.FAILED,
                code="UNEXPECTED_MEDIA_AGENT_FAILURE",
                message=(
                    "An unexpected media-processing "
                    "error occurred."
                ),
                recoverable=False,
                details={
                    "exception_type": (
                        type(error).__name__
                    ),
                },
                started_at=started_at,
            )

    def _validate_local_request(
        self,
        request: MediaProcessingRequest,
    ) -> Path:
        """Validate one local-file request."""

        if (
            request.source_type
            != InputSourceType.LOCAL_FILE
        ):
            raise ValueError(
                "This method requires a local-file request."
            )

        if request.local_file_path is None:
            raise ValueError(
                "local_file_path is required."
            )

        local_path = validate_file_exists(
            request.local_file_path
        )

        validate_supported_input(
            local_path
        )

        validate_file_size(
            local_path,
            self.settings.max_file_size_bytes,
        )

        return local_path

    def _copy_input_to_job(
        self,
        *,
        source_path: Path,
        request: MediaProcessingRequest,
        job_paths: JobPaths,
    ) -> Path:
        """Copy the user input into the isolated job directory."""

        requested_name = (
            request.original_filename
            or source_path.name
        )

        safe_filename = sanitize_filename(
            requested_name
        )

        source_extension = (
            get_file_extension(
                source_path
            )
        )

        if (
            get_file_extension(
                safe_filename
            )
            != source_extension
        ):
            safe_filename = (
                f"{Path(safe_filename).stem}"
                f"{source_extension}"
            )

        destination_path = (
            job_paths.input
            / safe_filename
        ).resolve()

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if (
            source_path.resolve()
            != destination_path
        ):
            shutil.copy2(
                source_path,
                destination_path,
            )

        return destination_path

    def _assess_suitability(
        self,
        *,
        request: MediaProcessingRequest,
        input_probe: MediaProbeResult,
        conversion_result: AudioConversionResult,
        vad_result: VADResult,
        warnings: list[WarningDetail],
        started_at: float,
        media_title: str | None,
        media_uploader: str | None,
    ) -> MediaProcessingResult:
        """Decide whether the audio can continue to transcription."""

        metadata = self._build_media_metadata(
            request=request,
            input_probe=input_probe,
            media_title=media_title,
            media_uploader=media_uploader,
        )

        audio_quality = (
            vad_result.audio_quality
        )

        if not audio_quality.speech_detected:
            return MediaProcessingResult(
                job_id=request.job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                metadata=metadata,
                standardized_audio_path=(
                    conversion_result
                    .output_path
                ),
                standardized_format=(
                    STANDARD_AUDIO_FORMAT
                ),
                standardized_codec=(
                    STANDARD_AUDIO_CODEC
                ),
                standardized_sample_rate_hz=(
                    conversion_result
                    .sample_rate_hz
                ),
                standardized_channels=(
                    conversion_result.channels
                ),
                standardized_sample_width_bits=(
                    conversion_result
                    .sample_width_bits
                ),
                speech_segments=[],
                audio_quality=audio_quality,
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
            audio_quality
            .usable_speech_seconds
            < self.settings
            .min_usable_speech_seconds
        ):
            short_speech_warning = (
                WarningDetail(
                    code="INSUFFICIENT_SPEECH_DURATION",
                    message=(
                        "Usable speech duration is "
                        f"{audio_quality.usable_speech_seconds:.2f} "
                        "seconds, below the required "
                        f"{self.settings.min_usable_speech_seconds:.2f} "
                        "seconds."
                    ),
                    severity=Severity.WARNING,
                    agent=(
                        AgentName.MEDIA_PROCESSING
                    ),
                    details={
                        "usable_speech_seconds": (
                            audio_quality
                            .usable_speech_seconds
                        ),
                        "required_seconds": (
                            self.settings
                            .min_usable_speech_seconds
                        ),
                    },
                )
            )

            if not any(
                warning.code
                == short_speech_warning.code
                for warning in warnings
            ):
                warnings.append(
                    short_speech_warning
                )

            return MediaProcessingResult(
                job_id=request.job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                metadata=metadata,
                standardized_audio_path=(
                    conversion_result
                    .output_path
                ),
                standardized_format=(
                    STANDARD_AUDIO_FORMAT
                ),
                standardized_codec=(
                    STANDARD_AUDIO_CODEC
                ),
                standardized_sample_rate_hz=(
                    conversion_result
                    .sample_rate_hz
                ),
                standardized_channels=(
                    conversion_result.channels
                ),
                standardized_sample_width_bits=(
                    conversion_result
                    .sample_width_bits
                ),
                speech_segments=(
                    vad_result.segments
                ),
                audio_quality=audio_quality,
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

        return MediaProcessingResult(
            job_id=request.job_id,
            status=status,
            metadata=metadata,
            standardized_audio_path=(
                conversion_result.output_path
            ),
            standardized_format=(
                STANDARD_AUDIO_FORMAT
            ),
            standardized_codec=(
                STANDARD_AUDIO_CODEC
            ),
            standardized_sample_rate_hz=(
                conversion_result
                .sample_rate_hz
            ),
            standardized_channels=(
                conversion_result.channels
            ),
            standardized_sample_width_bits=(
                conversion_result
                .sample_width_bits
            ),
            speech_segments=(
                vad_result.segments
            ),
            audio_quality=audio_quality,
            warnings=warnings,
            errors=[],
            next_agent=(
                AgentName.TRANSCRIPTION
            ),
            can_continue=True,
            processing_time_seconds=(
                self._elapsed_seconds(
                    started_at
                )
            ),
        )

    def _build_media_metadata(
        self,
        *,
        request: MediaProcessingRequest,
        input_probe: MediaProbeResult,
        media_title: str | None,
        media_uploader: str | None,
    ) -> MediaMetadata:
        """Convert FFmpeg metadata to the Agent 1 schema."""

        audio_stream = (
            input_probe.audio_stream
        )
        url_type = (
            classify_public_url(
                request.source_value
            )
            if request.source_type
            == InputSourceType.PUBLIC_URL
            else None
        )

        return MediaMetadata(
            source_type=request.source_type,
            source_name=request.source_value,
            url_type=(
                url_type
                or request.expected_url_type
            ),
            local_media_path=(
                input_probe.media_path
            ),
            original_filename=(
                request.original_filename
                or input_probe.media_path.name
            ),
            file_extension=(
                input_probe.file_extension
            ),
            file_size_bytes=(
                input_probe.file_size_bytes
            ),
            container_format=(
                input_probe.container_format
            ),
            duration_seconds=(
                input_probe.duration_seconds
            ),
            audio_stream_present=(
                input_probe
                .audio_stream_present
            ),
            video_stream_present=(
                input_probe
                .video_stream_present
            ),
            audio_codec=(
                audio_stream.codec_name
                if audio_stream
                else None
            ),
            original_sample_rate_hz=(
                audio_stream.sample_rate_hz
                if audio_stream
                else None
            ),
            original_channels=(
                audio_stream.channels
                if audio_stream
                else None
            ),
            original_bit_rate=(
                audio_stream.bit_rate
                if audio_stream
                else None
            ),
            media_title=media_title,
            media_uploader=media_uploader,
        )

    def _build_quality_warnings(
        self,
        vad_result: VADResult,
    ) -> list[WarningDetail]:
        """Translate technical quality flags into warnings."""

        quality = vad_result.audio_quality

        warnings: list[
            WarningDetail
        ] = []

        if quality.clipping_detected:
            warnings.append(
                WarningDetail(
                    code="AUDIO_CLIPPING_DETECTED",
                    message=(
                        "Possible audio clipping was detected."
                    ),
                    severity=Severity.WARNING,
                    agent=(
                        AgentName.MEDIA_PROCESSING
                    ),
                )
            )

        if (
            quality
            .excessive_silence_detected
        ):
            warnings.append(
                WarningDetail(
                    code="EXCESSIVE_SILENCE",
                    message=(
                        "The recording contains a high "
                        "proportion of silence."
                    ),
                    severity=Severity.WARNING,
                    agent=(
                        AgentName.MEDIA_PROCESSING
                    ),
                    details={
                        "silence_ratio": (
                            quality.silence_ratio
                        ),
                    },
                )
            )

        if (
            quality.background_noise_level
            == "high"
        ):
            warnings.append(
                WarningDetail(
                    code="HIGH_BACKGROUND_NOISE",
                    message=(
                        "High background noise may affect "
                        "downstream speech analysis."
                    ),
                    severity=Severity.WARNING,
                    agent=(
                        AgentName.MEDIA_PROCESSING
                    ),
                )
            )

        if (
            quality.quality_label
            == "moderate"
        ):
            warnings.append(
                WarningDetail(
                    code="MODERATE_AUDIO_QUALITY",
                    message=(
                        "The recording has moderate "
                        "technical audio quality."
                    ),
                    severity=Severity.WARNING,
                    agent=(
                        AgentName.MEDIA_PROCESSING
                    ),
                )
            )

        return warnings

    def _build_error_result(
        self,
        *,
        request: MediaProcessingRequest,
        status: AgentStatus,
        code: str,
        message: str,
        recoverable: bool,
        started_at: float,
        details: dict | None = None,
    ) -> MediaProcessingResult:
        """Build a structured stopping result."""

        error = ErrorDetail(
            code=code,
            message=message,
            severity=Severity.ERROR,
            agent=(
                AgentName.MEDIA_PROCESSING
            ),
            recoverable=recoverable,
            details=details or {},
        )

        log_agent_event(
            self.logger,
            message=message,
            job_id=request.job_id,
            agent_name=(
                AgentName.MEDIA_PROCESSING.value
            ),
            event_name=code.lower(),
        )

        return MediaProcessingResult(
            job_id=request.job_id,
            status=status,
            metadata=None,
            standardized_audio_path=None,
            speech_segments=[],
            audio_quality=None,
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
        return round(
            time.perf_counter()
            - started_at,
            4,
        )