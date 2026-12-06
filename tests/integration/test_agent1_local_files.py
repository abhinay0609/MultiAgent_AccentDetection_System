"""Local integration tests for Agent 1.

These tests use real FFmpeg, ffprobe, librosa and soundfile.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import soundfile as sf

from src.agents.media_processing_agent import (
    MediaProcessingAgent,
)
from src.config.constants import (
    InputSourceType,
)
from src.config.settings import Settings
from src.schemas.common import (
    AgentStatus,
)
from src.schemas.media import (
    MediaProcessingRequest,
)
from src.services.ffmpeg_service import (
    FFmpegService,
)
from src.services.vad_service import (
    VADConfiguration,
    VADService,
)
from src.utils.job_paths import (
    JobPathManager,
)

FFMPEG_AVAILABLE = (
    shutil.which("ffmpeg") is not None
    and shutil.which("ffprobe") is not None
)

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE,
    reason=(
        "FFmpeg and ffprobe "
        "are not installed."
    ),
)


def create_tone_waveform(
    duration_seconds: float,
    *,
    sample_rate_hz: int,
    channels: int = 1,
    amplitude: float = 0.4,
    frequency_hz: float = 440.0,
) -> np.ndarray:
    sample_count = int(
        duration_seconds
        * sample_rate_hz
    )

    time_values = (
        np.arange(
            sample_count,
            dtype=np.float32,
        )
        / sample_rate_hz
    )

    mono = (
        amplitude
        * np.sin(
            2
            * np.pi
            * frequency_hz
            * time_values
        )
    ).astype(np.float32)

    if channels == 1:
        return mono

    return np.column_stack(
        [mono] * channels
    )


def write_wav(
    path: Path,
    *,
    speech_duration_seconds: float,
    sample_rate_hz: int = 16_000,
    channels: int = 1,
    leading_silence_seconds: float = 0.5,
    trailing_silence_seconds: float = 0.5,
) -> Path:
    leading = np.zeros(
        (
            int(
                leading_silence_seconds
                * sample_rate_hz
            ),
            channels,
        )
        if channels > 1
        else int(
            leading_silence_seconds
            * sample_rate_hz
        ),
        dtype=np.float32,
    )

    speech = create_tone_waveform(
        speech_duration_seconds,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
    )

    trailing = np.zeros(
        (
            int(
                trailing_silence_seconds
                * sample_rate_hz
            ),
            channels,
        )
        if channels > 1
        else int(
            trailing_silence_seconds
            * sample_rate_hz
        ),
        dtype=np.float32,
    )

    waveform = np.concatenate(
        [
            leading,
            speech,
            trailing,
        ],
        axis=0,
    )

    sf.write(
        path,
        waveform,
        sample_rate_hz,
        subtype="PCM_16",
    )

    return path


def write_silent_wav(
    path: Path,
    *,
    duration_seconds: float = 12.0,
    sample_rate_hz: int = 16_000,
) -> Path:
    waveform = np.zeros(
        int(
            duration_seconds
            * sample_rate_hz
        ),
        dtype=np.float32,
    )

    sf.write(
        path,
        waveform,
        sample_rate_hz,
        subtype="PCM_16",
    )

    return path


def convert_with_ffmpeg(
    input_path: Path,
    output_path: Path,
) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            str(output_path),
        ],
        check=True,
    )

    return output_path


def create_mp4(
    audio_path: Path,
    output_path: Path,
) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=25:d=14",
            "-i",
            str(audio_path),
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(output_path),
        ],
        check=True,
    )

    return output_path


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
        max_file_size_mb=50,
        max_media_duration_seconds=60,
        min_usable_speech_seconds=10.0,
    )


@pytest.fixture
def agent(
    settings: Settings,
) -> MediaProcessingAgent:
    ffmpeg_service = FFmpegService(
        settings=settings
    )

    vad_service = VADService(
        settings=settings,
        configuration=VADConfiguration(
            top_db=25.0,
            minimum_segment_duration_seconds=0.20,
            merge_gap_seconds=0.40,
        ),
    )

    return MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=ffmpeg_service,
        vad_service=vad_service,
        job_path_manager=(
            JobPathManager(
                settings.jobs_directory
            )
        ),
    )


def create_request(
    path: Path,
) -> MediaProcessingRequest:
    return MediaProcessingRequest(
        job_id=uuid4(),
        source_type=(
            InputSourceType.LOCAL_FILE
        ),
        local_file_path=path,
        original_filename=path.name,
    )


def assert_successful_standardization(
    result,
) -> None:
    assert result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }

    assert result.can_continue
    assert (
        result.standardized_audio_path
        is not None
    )
    assert (
        result.standardized_audio_path
        .is_file()
    )
    assert (
        result.standardized_sample_rate_hz
        == 16_000
    )
    assert result.standardized_channels == 1
    assert (
        result.standardized_sample_width_bits
        == 16
    )
    assert result.audio_quality is not None
    assert (
        result.audio_quality
        .usable_speech_seconds
        >= 10.0
    )


def test_valid_wav(
    agent,
    tmp_path,
) -> None:
    input_path = write_wav(
        tmp_path / "valid.wav",
        speech_duration_seconds=12.0,
    )

    result = agent.process(
        create_request(
            input_path
        )
    )

    assert_successful_standardization(
        result
    )


def test_valid_mp3(
    agent,
    tmp_path,
) -> None:
    wav_path = write_wav(
        tmp_path / "source.wav",
        speech_duration_seconds=12.0,
    )

    mp3_path = convert_with_ffmpeg(
        wav_path,
        tmp_path / "valid.mp3",
    )

    result = agent.process(
        create_request(
            mp3_path
        )
    )

    assert_successful_standardization(
        result
    )


def test_valid_mp4(
    agent,
    tmp_path,
) -> None:
    audio_path = write_wav(
        tmp_path / "source.wav",
        speech_duration_seconds=12.0,
    )

    mp4_path = create_mp4(
        audio_path,
        tmp_path / "valid.mp4",
    )

    result = agent.process(
        create_request(
            mp4_path
        )
    )

    assert_successful_standardization(
        result
    )

    assert result.metadata is not None
    assert (
        result.metadata
        .video_stream_present
    )


def test_stereo_44khz_is_converted(
    agent,
    tmp_path,
) -> None:
    input_path = write_wav(
        tmp_path / "stereo.wav",
        speech_duration_seconds=12.0,
        sample_rate_hz=44_100,
        channels=2,
    )

    result = agent.process(
        create_request(
            input_path
        )
    )

    assert_successful_standardization(
        result
    )

    assert result.metadata is not None
    assert (
        result.metadata
        .original_sample_rate_hz
        == 44_100
    )
    assert (
        result.metadata
        .original_channels
        == 2
    )


def test_silent_audio_stops(
    agent,
    tmp_path,
) -> None:
    input_path = write_silent_wav(
        tmp_path / "silent.wav"
    )

    result = agent.process(
        create_request(
            input_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .INSUFFICIENT_EVIDENCE
    )
    assert not result.can_continue
    assert result.audio_quality is not None
    assert (
        result.audio_quality
        .speech_detected
        is False
    )


def test_short_speech_stops(
    agent,
    tmp_path,
) -> None:
    input_path = write_wav(
        tmp_path / "short.wav",
        speech_duration_seconds=3.0,
    )

    result = agent.process(
        create_request(
            input_path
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
        == "INSUFFICIENT_SPEECH_DURATION"
        for warning in result.warnings
    )


def test_unsupported_format_stops(
    agent,
    tmp_path,
) -> None:
    input_path = (
        tmp_path
        / "invalid.txt"
    )

    input_path.write_text(
        "not media",
        encoding="utf-8",
    )

    result = agent.process(
        create_request(
            input_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .UNSUPPORTED_INPUT
    )
    assert not result.can_continue


def test_missing_file_stops(
    agent,
    tmp_path,
) -> None:
    input_path = (
        tmp_path
        / "missing.mp3"
    )

    result = agent.process(
        create_request(
            input_path
        )
    )

    assert (
        result.status
        == AgentStatus
        .UNSUPPORTED_INPUT
    )
    assert not result.can_continue


def test_corrupted_file_fails(
    agent,
    tmp_path,
) -> None:
    input_path = (
        tmp_path
        / "corrupted.mp3"
    )

    input_path.write_bytes(
        b"this is not valid media"
    )

    result = agent.process(
        create_request(
            input_path
        )
    )

    assert (
        result.status
        == AgentStatus.FAILED
    )
    assert not result.can_continue
    assert (
        result.errors[0].code
        == "MEDIA_PROCESSING_FAILURE"
    )