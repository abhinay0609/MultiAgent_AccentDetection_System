"""Unit tests for MediaProcessingAgent."""

from pathlib import Path
from uuid import uuid4

import pytest

from src.agents.media_processing_agent import (
    MediaProcessingAgent,
)
from src.config.constants import (
    InputSourceType,
    SupportedURLType,
)
from src.config.settings import Settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.media import (
    AudioQuality,
    MediaProcessingRequest,
    SpeechSegment,
)
from src.services.ffmpeg_service import (
    AudioConversionResult,
    AudioStreamInfo,
    MediaProbeResult,
)
from src.services.public_url_download_service import (
    PublicURLDownloadResult,
)
from src.services.vad_service import (
    VADResult,
)
from src.utils.job_paths import (
    JobPathManager,
)


def create_probe_result(
    media_path: Path,
    *,
    duration_seconds: float = 20.0,
    sample_rate_hz: int = 44_100,
    channels: int = 2,
    video_present: bool = False,
) -> MediaProbeResult:
    audio_stream = AudioStreamInfo(
        stream_index=0,
        codec_name="mp3",
        codec_long_name="MP3",
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        channel_layout="stereo",
        bit_rate=128_000,
        duration_seconds=(
            duration_seconds
        ),
    )

    return MediaProbeResult(
        media_path=media_path,
        file_extension=(
            media_path.suffix.lower()
        ),
        file_size_bytes=1000,
        container_format="mp3",
        container_format_long_name=(
            "MPEG audio"
        ),
        duration_seconds=(
            duration_seconds
        ),
        overall_bit_rate=128_000,
        audio_stream_present=True,
        video_stream_present=(
            video_present
        ),
        audio_stream=audio_stream,
        video_stream=None,
        raw_probe_data={},
    )


def create_conversion_result(
    input_path: Path,
    output_path: Path,
    *,
    duration_seconds: float = 20.0,
) -> AudioConversionResult:
    input_probe = create_probe_result(
        input_path,
        duration_seconds=(
            duration_seconds
        ),
    )

    output_probe = create_probe_result(
        output_path,
        duration_seconds=(
            duration_seconds
        ),
        sample_rate_hz=16_000,
        channels=1,
    )

    output_probe = MediaProbeResult(
        media_path=output_probe.media_path,
        file_extension=".wav",
        file_size_bytes=1000,
        container_format="wav",
        container_format_long_name=(
            "WAV"
        ),
        duration_seconds=(
            duration_seconds
        ),
        overall_bit_rate=256_000,
        audio_stream_present=True,
        video_stream_present=False,
        audio_stream=AudioStreamInfo(
            stream_index=0,
            codec_name="pcm_s16le",
            codec_long_name=(
                "PCM signed 16-bit"
            ),
            sample_rate_hz=16_000,
            channels=1,
            channel_layout="mono",
            bit_rate=256_000,
            duration_seconds=(
                duration_seconds
            ),
        ),
        video_stream=None,
        raw_probe_data={},
    )

    return AudioConversionResult(
        input_path=input_path,
        output_path=output_path,
        input_metadata=input_probe,
        output_metadata=output_probe,
        sample_rate_hz=16_000,
        channels=1,
        sample_width_bits=16,
        codec_name="pcm_s16le",
        duration_seconds=(
            duration_seconds
        ),
    )


def create_vad_result(
    audio_path: Path,
    *,
    total_seconds: float = 20.0,
    usable_seconds: float = 15.0,
    speech_detected: bool = True,
    quality_label: str = "good",
    clipping_detected: bool = False,
) -> VADResult:
    if speech_detected:
        segments = [
            SpeechSegment(
                segment_id="SEG-0001",
                start_seconds=1.0,
                end_seconds=(
                    1.0
                    + usable_seconds
                ),
                duration_seconds=(
                    usable_seconds
                ),
            )
        ]
    else:
        segments = []

    silence_seconds = max(
        0.0,
        total_seconds
        - usable_seconds,
    )

    speech_ratio = (
        usable_seconds
        / total_seconds
        if total_seconds
        else 0
    )

    silence_ratio = (
        silence_seconds
        / total_seconds
        if total_seconds
        else 1
    )

    quality = AudioQuality(
        speech_detected=(
            speech_detected
        ),
        total_duration_seconds=(
            total_seconds
        ),
        usable_speech_seconds=(
            usable_seconds
        ),
        speech_ratio=(
            speech_ratio
        ),
        silence_duration_seconds=(
            silence_seconds
        ),
        silence_ratio=(
            silence_ratio
        ),
        average_rms_energy=0.1,
        peak_amplitude=0.5,
        clipping_detected=(
            clipping_detected
        ),
        excessive_silence_detected=(
            silence_ratio >= 0.70
        ),
        possible_multiple_speakers=False,
        background_noise_level="low",
        quality_label=quality_label,
        quality_score=0.8,
    )

    return VADResult(
        audio_path=audio_path,
        segments=segments,
        audio_quality=quality,
        sample_rate_hz=16_000,
        sample_count=int(
            total_seconds
            * 16_000
        ),
    )


class FakeFFmpegService:
    """Minimal FFmpeg fake for Agent 1 tests."""

    def inspect_media(
        self,
        media_path,
        **kwargs,
    ):
        path = Path(media_path)

        return create_probe_result(
            path
        )

    def convert_to_standard_wav(
        self,
        input_path,
        output_path,
        **kwargs,
    ):
        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_bytes(
            b"fake wav content"
        )

        return create_conversion_result(
            Path(input_path),
            output_path,
        )


class FakeVADService:
    def __init__(
        self,
        result_factory,
    ) -> None:
        self.result_factory = (
            result_factory
        )

    def analyze(
        self,
        audio_path,
    ):
        return self.result_factory(
            Path(audio_path)
        )


class FakePublicURLDownloadService:
    def download(
        self,
        url,
        download_directory,
    ):
        assert "youtube.com" in url
        audio_path = (
            Path(download_directory)
            / "youtube_audio.mp3"
        )
        audio_path.write_bytes(
            b"fake downloaded audio"
        )
        return PublicURLDownloadResult(
            audio_path=audio_path,
            title="Sample recording",
            uploader="Sample uploader",
        )


@pytest.fixture
def settings(
    tmp_path,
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
        min_usable_speech_seconds=10.0,
    )


def create_local_request(
    file_path: Path,
) -> MediaProcessingRequest:
    return MediaProcessingRequest(
        job_id=uuid4(),
        source_type=(
            InputSourceType.LOCAL_FILE
        ),
        local_file_path=file_path,
        original_filename=(
            file_path.name
        ),
    )


def test_valid_local_file_returns_success(
    settings,
    tmp_path,
) -> None:
    input_file = (
        tmp_path
        / "sample.mp3"
    )

    input_file.write_bytes(
        b"input data"
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path
            )
        ),
        job_path_manager=(
            JobPathManager(
                settings.jobs_directory
            )
        ),
    )

    result = agent.process(
        create_local_request(
            input_file
        )
    )

    assert (
        result.status
        == AgentStatus.SUCCESS
    )
    assert result.can_continue
    assert (
        result.next_agent
        == AgentName.TRANSCRIPTION
    )
    assert (
        result.standardized_audio_path
        is not None
    )
    assert (
        result.standardized_audio_path
        .exists()
    )


def test_silent_audio_returns_insufficient_evidence(
    settings,
    tmp_path,
) -> None:
    input_file = (
        tmp_path
        / "silent.wav"
    )

    input_file.write_bytes(
        b"input data"
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path,
                usable_seconds=0.0,
                speech_detected=False,
                quality_label="poor",
            )
        ),
    )

    result = agent.process(
        create_local_request(
            input_file
        )
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )
    assert not result.can_continue
    assert result.next_agent is None


def test_short_speech_returns_insufficient_evidence(
    settings,
    tmp_path,
) -> None:
    input_file = (
        tmp_path
        / "short.wav"
    )

    input_file.write_bytes(
        b"input data"
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path,
                total_seconds=8.0,
                usable_seconds=5.0,
                quality_label="poor",
            )
        ),
    )

    result = agent.process(
        create_local_request(
            input_file
        )
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )

    assert any(
        warning.code
        == "INSUFFICIENT_SPEECH_DURATION"
        for warning in result.warnings
    )


def test_clipping_produces_success_with_warning(
    settings,
    tmp_path,
) -> None:
    input_file = (
        tmp_path
        / "clipped.wav"
    )

    input_file.write_bytes(
        b"input data"
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path,
                clipping_detected=True,
                quality_label="poor",
            )
        ),
    )

    result = agent.process(
        create_local_request(
            input_file
        )
    )

    assert (
        result.status
        == AgentStatus
        .SUCCESS_WITH_WARNINGS
    )

    assert any(
        warning.code
        == "AUDIO_CLIPPING_DETECTED"
        for warning in result.warnings
    )


def test_unsupported_extension_returns_structured_result(
    settings,
    tmp_path,
) -> None:
    input_file = (
        tmp_path
        / "sample.txt"
    )

    input_file.write_text(
        "not media",
        encoding="utf-8",
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path
            )
        ),
    )

    result = agent.process(
        create_local_request(
            input_file
        )
    )

    assert (
        result.status
        == AgentStatus
        .UNSUPPORTED_INPUT
    )
    assert not result.can_continue
    assert len(result.errors) == 1


def test_missing_file_returns_structured_result(
    settings,
    tmp_path,
) -> None:
    missing_path = (
        tmp_path
        / "missing.mp3"
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path
            )
        ),
    )

    result = agent.process(
        create_local_request(
            missing_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .UNSUPPORTED_INPUT
    )
    assert (
        result.errors[0].code
        == "INVALID_MEDIA_INPUT"
    )


def test_youtube_url_is_downloaded_and_processed(
    settings,
) -> None:
    request = MediaProcessingRequest(
        source_type=(
            InputSourceType.PUBLIC_URL
        ),
        public_url=(
            "https://www.youtube.com/"
            "watch?v=example"
        ),
        expected_url_type=(
            SupportedURLType.YOUTUBE
        ),
    )

    agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=(
            FakeFFmpegService()
        ),
        vad_service=FakeVADService(
            lambda path: create_vad_result(
                path
            )
        ),
        public_url_download_service=(
            FakePublicURLDownloadService()
        ),
    )

    result = agent.process(
        request
    )

    assert result.status == AgentStatus.SUCCESS
    assert result.can_continue
    assert result.metadata is not None
    assert result.metadata.source_type == InputSourceType.PUBLIC_URL
    assert (
        result.metadata.url_type
        == SupportedURLType.YOUTUBE
    )
    assert result.metadata.media_title == "Sample recording"
    assert result.metadata.media_uploader == "Sample uploader"
    assert (
        result.metadata.local_media_path
        == settings.jobs_directory
        / str(request.job_id)
        / "input"
        / "youtube_audio.mp3"
    )