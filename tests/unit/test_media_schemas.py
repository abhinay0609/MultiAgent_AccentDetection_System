"""Unit tests for Agent 1 media schemas."""

from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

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
from src.schemas.media import (
    AudioQuality,
    MediaMetadata,
    MediaProcessingRequest,
    MediaProcessingResult,
    SpeechSegment,
)


def test_local_media_request() -> None:
    request = MediaProcessingRequest(
        source_type=InputSourceType.LOCAL_FILE,
        local_file_path=Path("data/test_samples/sample.mp3"),
        original_filename="sample.mp3",
    )

    assert request.public_url is None
    assert request.source_value.endswith(
        "sample.mp3"
    )


def test_public_url_request() -> None:
    request = MediaProcessingRequest(
        source_type=InputSourceType.PUBLIC_URL,
        public_url=(
            "https://www.youtube.com/watch?v=example"
        ),
        expected_url_type=SupportedURLType.YOUTUBE,
    )

    assert request.local_file_path is None
    assert request.public_url is not None


def test_local_request_requires_file_path() -> None:
    with pytest.raises(ValidationError):
        MediaProcessingRequest(
            source_type=InputSourceType.LOCAL_FILE,
        )


def test_public_url_request_rejects_local_file() -> None:
    with pytest.raises(ValidationError):
        MediaProcessingRequest(
            source_type=InputSourceType.PUBLIC_URL,
            public_url="https://example.com/sample.mp4",
            local_file_path=Path("sample.mp4"),
        )


def test_valid_speech_segment() -> None:
    segment = SpeechSegment(
        segment_id="SEG-001",
        start_seconds=1.0,
        end_seconds=4.5,
        duration_seconds=3.5,
    )

    assert segment.usable is True


def test_invalid_speech_segment_duration() -> None:
    with pytest.raises(ValidationError):
        SpeechSegment(
            segment_id="SEG-001",
            start_seconds=1.0,
            end_seconds=4.5,
            duration_seconds=2.0,
        )


def test_unusable_segment_requires_reason() -> None:
    with pytest.raises(ValidationError):
        SpeechSegment(
            segment_id="SEG-002",
            start_seconds=5.0,
            end_seconds=6.0,
            duration_seconds=1.0,
            usable=False,
        )


def test_valid_audio_quality() -> None:
    quality = AudioQuality(
        speech_detected=True,
        total_duration_seconds=20.0,
        usable_speech_seconds=15.0,
        speech_ratio=0.75,
        silence_duration_seconds=5.0,
        silence_ratio=0.25,
        quality_label="good",
    )

    assert quality.speech_detected is True
    assert quality.usable_speech_seconds == 15.0


def test_audio_quality_rejects_invalid_speech_ratio() -> None:
    with pytest.raises(ValidationError):
        AudioQuality(
            speech_detected=True,
            total_duration_seconds=20.0,
            usable_speech_seconds=15.0,
            speech_ratio=0.20,
            silence_duration_seconds=5.0,
            silence_ratio=0.25,
        )


def create_valid_metadata() -> MediaMetadata:
    return MediaMetadata(
        source_type=InputSourceType.LOCAL_FILE,
        source_name="sample.mp3",
        local_media_path=Path("data/jobs/job/input/sample.mp3"),
        original_filename="sample.mp3",
        file_extension=".mp3",
        file_size_bytes=1000,
        container_format="mp3",
        duration_seconds=20.0,
        audio_stream_present=True,
        video_stream_present=False,
        audio_codec="mp3",
        original_sample_rate_hz=44_100,
        original_channels=2,
    )


def create_valid_audio_quality() -> AudioQuality:
    return AudioQuality(
        speech_detected=True,
        total_duration_seconds=20.0,
        usable_speech_seconds=15.0,
        speech_ratio=0.75,
        silence_duration_seconds=5.0,
        silence_ratio=0.25,
        quality_label="good",
    )


def test_successful_media_result() -> None:
    result = MediaProcessingResult(
        job_id=uuid4(),
        status=AgentStatus.SUCCESS,
        metadata=create_valid_metadata(),
        standardized_audio_path=Path(
            "data/jobs/job/working/standardized_audio.wav"
        ),
        standardized_format="wav",
        standardized_codec="pcm_s16le",
        standardized_sample_rate_hz=16_000,
        standardized_channels=1,
        standardized_sample_width_bits=16,
        audio_quality=create_valid_audio_quality(),
        next_agent=AgentName.TRANSCRIPTION,
        can_continue=True,
    )

    assert result.can_continue is True
    assert (
        result.next_agent
        == AgentName.TRANSCRIPTION
    )


def test_success_with_warnings_requires_warning() -> None:
    with pytest.raises(ValidationError):
        MediaProcessingResult(
            job_id=uuid4(),
            status=AgentStatus.SUCCESS_WITH_WARNINGS,
            metadata=create_valid_metadata(),
            standardized_audio_path=Path(
                "standardized_audio.wav"
            ),
            standardized_format="wav",
            standardized_codec="pcm_s16le",
            standardized_sample_rate_hz=16_000,
            standardized_channels=1,
            standardized_sample_width_bits=16,
            audio_quality=create_valid_audio_quality(),
            next_agent=AgentName.TRANSCRIPTION,
            can_continue=True,
        )


def test_valid_success_with_warning() -> None:
    result = MediaProcessingResult(
        job_id=uuid4(),
        status=AgentStatus.SUCCESS_WITH_WARNINGS,
        metadata=create_valid_metadata(),
        standardized_audio_path=Path(
            "standardized_audio.wav"
        ),
        standardized_format="wav",
        standardized_codec="pcm_s16le",
        standardized_sample_rate_hz=16_000,
        standardized_channels=1,
        standardized_sample_width_bits=16,
        audio_quality=create_valid_audio_quality(),
        warnings=[
            WarningDetail(
                code="MODERATE_NOISE",
                message="Moderate background noise was detected.",
                agent=AgentName.MEDIA_PROCESSING,
            )
        ],
        next_agent=AgentName.TRANSCRIPTION,
        can_continue=True,
    )

    assert len(result.warnings) == 1


def test_failed_result_requires_error() -> None:
    with pytest.raises(ValidationError):
        MediaProcessingResult(
            job_id=uuid4(),
            status=AgentStatus.FAILED,
            can_continue=False,
        )


def test_valid_failed_result() -> None:
    result = MediaProcessingResult(
        job_id=uuid4(),
        status=AgentStatus.FAILED,
        errors=[
            ErrorDetail(
                code="FFMPEG_FAILURE",
                message="Media conversion failed.",
                agent=AgentName.MEDIA_PROCESSING,
            )
        ],
        can_continue=False,
    )

    assert result.can_continue is False
    assert len(result.errors) == 1