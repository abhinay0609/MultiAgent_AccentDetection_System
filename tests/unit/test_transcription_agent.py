"""Unit tests for Agent 2: Transcription Agent."""

from pathlib import Path
from uuid import uuid4

import pytest

from src.agents.transcription_agent import (
    TranscriptionAgent,
)
from src.config.constants import (
    InputSourceType,
)
from src.config.settings import Settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.media import (
    AudioQuality,
    MediaMetadata,
    MediaProcessingResult,
)
from src.schemas.transcription import (
    LanguageDetection,
    TranscriptionQuality,
    TranscriptSegment,
)
from src.services.transcription_service import (
    TranscriptionExecutionError,
    TranscriptionServiceResult,
)


def create_audio_file(
    tmp_path: Path,
) -> Path:
    audio_path = (
        tmp_path
        / "standardized.wav"
    )

    audio_path.write_bytes(
        b"test wav data"
    )

    return audio_path


def create_media_result(
    audio_path: Path,
    *,
    can_continue: bool = True,
    status: AgentStatus = AgentStatus.SUCCESS,
) -> MediaProcessingResult:
    if can_continue:
        metadata = MediaMetadata(
            source_type=InputSourceType.LOCAL_FILE,
            source_name="sample.wav",
            local_media_path=audio_path,
            original_filename="sample.wav",
            file_extension=".wav",
            file_size_bytes=max(
                1,
                audio_path.stat().st_size,
            ),
            container_format="wav",
            duration_seconds=10.0,
            audio_stream_present=True,
            video_stream_present=False,
            audio_codec="pcm_s16le",
            original_sample_rate_hz=16_000,
            original_channels=1,
        )

        quality = AudioQuality(
            speech_detected=True,
            total_duration_seconds=10.0,
            usable_speech_seconds=8.0,
            speech_ratio=0.8,
            silence_duration_seconds=2.0,
            silence_ratio=0.2,
            quality_label="good",
        )

        return MediaProcessingResult(
            job_id=uuid4(),
            status=status,
            metadata=metadata,
            standardized_audio_path=audio_path,
            standardized_format="wav",
            standardized_codec="pcm_s16le",
            standardized_sample_rate_hz=16_000,
            standardized_channels=1,
            standardized_sample_width_bits=16,
            audio_quality=quality,
            next_agent=AgentName.TRANSCRIPTION,
            can_continue=True,
        )

    return MediaProcessingResult(
        job_id=uuid4(),
        status=status,
        standardized_audio_path=audio_path,
        can_continue=False,
        next_agent=None,
    )


def create_language(
    *,
    language: str = "en",
    probability: float = 0.99,
) -> LanguageDetection:
    return LanguageDetection(
        detected_language=language,
        language_name=(
            "English"
            if language == "en"
            else "Spanish"
        ),
        language_probability=probability,
        expected_language="en",
        is_expected_language=(
            language == "en"
        ),
    )


def create_segment(
    *,
    index: int = 0,
    start: float = 0.0,
    end: float = 4.0,
    text: str = "This is clear English speech.",
    low_confidence: bool = False,
    usable: bool = True,
    exclusion_reason: str | None = None,
) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=(
            f"TRANS-{index + 1:04d}"
        ),
        segment_index=index,
        start_seconds=start,
        end_seconds=end,
        duration_seconds=(
            end - start
        ),
        text=text,
        average_log_probability=(
            -1.2
            if low_confidence
            else -0.2
        ),
        no_speech_probability=(
            0.7
            if not usable
            else 0.01
        ),
        compression_ratio=1.2,
        temperature=0.0,
        word_count=len(
            text.split()
        ),
        low_confidence=low_confidence,
        usable=usable,
        exclusion_reason=(
            exclusion_reason
        ),
    )


def create_quality(
    *,
    duration: float = 4.0,
    segments: list[
        TranscriptSegment
    ],
    quality_label: str = "good",
) -> TranscriptionQuality:
    usable_segments = [
        segment
        for segment in segments
        if segment.usable
    ]

    transcribed_duration = sum(
        segment.duration_seconds
        for segment in segments
    )

    return TranscriptionQuality(
        total_audio_duration_seconds=duration,
        transcribed_duration_seconds=min(
            transcribed_duration,
            duration,
        ),
        transcript_coverage_ratio=min(
            1.0,
            (
                transcribed_duration
                / duration
                if duration
                else 0.0
            ),
        ),
        segment_count=len(
            segments
        ),
        usable_segment_count=len(
            usable_segments
        ),
        low_confidence_segment_count=sum(
            segment.low_confidence
            for segment in segments
        ),
        excluded_segment_count=sum(
            not segment.usable
            for segment in segments
        ),
        total_word_count=sum(
            segment.word_count
            for segment in usable_segments
        ),
        average_segment_log_probability=-0.2,
        average_no_speech_probability=0.01,
        empty_transcript=(
            len(
                usable_segments
            )
            == 0
        ),
        quality_label=quality_label,
        quality_score=(
            0.9
            if quality_label == "good"
            else 0.5
        ),
    )


def create_service_result(
    audio_path: Path,
    *,
    language: str = "en",
    language_probability: float = 0.99,
    segments: list[
        TranscriptSegment
    ] | None = None,
    quality_label: str = "good",
) -> TranscriptionServiceResult:
    if segments is None:
        segments = [
            create_segment()
        ]

    usable_text = " ".join(
        segment.text
        for segment in segments
        if segment.usable
    )

    raw_text = " ".join(
        segment.text
        for segment in segments
    )

    quality = create_quality(
        duration=max(
            4.0,
            max(
                (
                    segment.end_seconds
                    for segment in segments
                ),
                default=4.0,
            ),
        ),
        segments=segments,
        quality_label=quality_label,
    )

    return TranscriptionServiceResult(
        input_audio_path=audio_path,
        model_name="small.en",
        model_device="cpu",
        compute_type="int8",
        language=create_language(
            language=language,
            probability=(
                language_probability
            ),
        ),
        segments=segments,
        raw_transcript=raw_text,
        display_transcript=usable_text,
        quality=quality,
        processing_time_seconds=0.5,
    )


class FakeTranscriptionService:
    def __init__(
        self,
        result=None,
        error=None,
    ) -> None:
        self.result = result
        self.error = error

    def transcribe(
        self,
        audio_path,
    ):
        if self.error is not None:
            raise self.error

        return self.result


@pytest.fixture
def settings(
    tmp_path: Path,
) -> Settings:
    return Settings(
        _env_file=None,
        jobs_directory=(
            tmp_path
            / "jobs"
        ),
        reports_directory=(
            tmp_path
            / "reports"
        ),
        logs_directory=(
            tmp_path
            / "logs"
        ),
    )


def test_clear_english_continues(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    service_result = (
        create_service_result(
            audio_path
        )
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=service_result
            )
        ),
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    assert result.status == AgentStatus.SUCCESS
    assert result.can_continue
    assert (
        result.next_agent
        == AgentName.SPEECH_EVIDENCE
    )
    assert result.language is not None
    assert (
        result.language.detected_language
        == "en"
    )
    assert len(result.segments) == 1
    assert result.display_transcript


def test_non_english_stops(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    service_result = (
        create_service_result(
            audio_path,
            language="es",
            language_probability=0.95,
        )
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=service_result
            )
        ),
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )
    assert not result.can_continue
    assert result.next_agent is None

    assert any(
        warning.code
        == "NON_ENGLISH_SPEECH"
        for warning in result.warnings
    )


def test_silence_empty_transcript_stops(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    service_result = (
        create_service_result(
            audio_path,
            segments=[],
            quality_label="poor",
        )
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=service_result
            )
        ),
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )
    assert not result.can_continue

    assert any(
        warning.code
        == "EMPTY_TRANSCRIPT"
        for warning in result.warnings
    )


def test_noisy_english_continues_with_warning(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    segments = [
        create_segment(
            index=0,
            start=0.0,
            end=4.0,
            text=(
                "This is noisy but usable "
                "English speech."
            ),
            low_confidence=True,
            usable=True,
        )
    ]

    service_result = (
        create_service_result(
            audio_path,
            segments=segments,
            quality_label="moderate",
        )
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=service_result
            )
        ),
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .SUCCESS_WITH_WARNINGS
    )
    assert result.can_continue

    warning_codes = {
        warning.code
        for warning in result.warnings
    }

    assert (
        "LOW_CONFIDENCE_TRANSCRIPT_SEGMENTS"
        in warning_codes
    )

    assert (
        "MODERATE_TRANSCRIPTION_QUALITY"
        in warning_codes
    )


def test_very_short_transcript_stops(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    segment = create_segment(
        start=0.0,
        end=0.8,
        text="Hello.",
    )

    service_result = (
        create_service_result(
            audio_path,
            segments=[segment],
        )
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=service_result
            )
        ),
        minimum_words=3,
        minimum_transcribed_duration_seconds=1.0,
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )
    assert not result.can_continue

    assert any(
        warning.code
        == "TRANSCRIPT_TOO_SHORT"
        for warning in result.warnings
    )


def test_timestamp_order_is_preserved(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    segments = [
        create_segment(
            index=0,
            start=0.0,
            end=2.0,
            text="First segment text.",
        ),
        create_segment(
            index=1,
            start=2.0,
            end=5.0,
            text="Second segment text.",
        ),
        create_segment(
            index=2,
            start=5.0,
            end=8.0,
            text="Third segment text.",
        ),
    ]

    service_result = (
        create_service_result(
            audio_path,
            segments=segments,
        )
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=service_result
            )
        ),
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    starts = [
        segment.start_seconds
        for segment in result.segments
    ]

    assert starts == sorted(
        starts
    )

    assert [
        segment.segment_id
        for segment in result.segments
    ] == [
        "TRANS-0001",
        "TRANS-0002",
        "TRANS-0003",
    ]


def test_service_failure_returns_failed_result(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                error=TranscriptionExecutionError(
                    "ASR failed."
                )
            )
        ),
    )

    result = agent.process(
        create_media_result(
            audio_path
        )
    )

    assert (
        result.status
        == AgentStatus.FAILED
    )
    assert not result.can_continue
    assert (
        result.errors[0].code
        == "ASR_TRANSCRIPTION_FAILURE"
    )


def test_agent1_stop_is_respected(
    settings: Settings,
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    media_result = create_media_result(
        audio_path,
        can_continue=False,
        status=(
            AgentStatus
            .INSUFFICIENT_EVIDENCE
        ),
    )

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=(
            FakeTranscriptionService(
                result=None
            )
        ),
    )

    result = agent.process(
        media_result
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )
    assert not result.can_continue