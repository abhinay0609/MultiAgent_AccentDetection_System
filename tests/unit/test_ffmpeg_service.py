"""Unit and local integration tests for FFmpegService."""

import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from src.config.settings import Settings
from src.services.ffmpeg_service import (
    AudioConversionError,
    AudioStreamNotFoundError,
    FFmpegService,
    MediaDurationError,
    MediaInspectionError,
)

FFMPEG_AVAILABLE = (
    shutil.which("ffmpeg") is not None
    and shutil.which("ffprobe") is not None
)

pytestmark = pytest.mark.skipif(
    not FFMPEG_AVAILABLE,
    reason="FFmpeg and ffprobe are not installed.",
)


def create_test_wav(
    output_path: Path,
    *,
    duration_seconds: float = 2.0,
    sample_rate_hz: int = 44_100,
    channels: int = 2,
    frequency_hz: float = 440.0,
) -> Path:
    """Create a small 16-bit PCM sine-wave WAV fixture."""

    frame_count = int(
        duration_seconds
        * sample_rate_hz
    )

    amplitude = 10_000

    with wave.open(
        str(output_path),
        "wb",
    ) as wav_file:
        wav_file.setnchannels(
            channels
        )
        wav_file.setsampwidth(
            2
        )
        wav_file.setframerate(
            sample_rate_hz
        )

        for frame_index in range(
            frame_count
        ):
            sample_value = int(
                amplitude
                * math.sin(
                    2
                    * math.pi
                    * frequency_hz
                    * frame_index
                    / sample_rate_hz
                )
            )

            sample_bytes = struct.pack(
                "<h",
                sample_value,
            )

            wav_file.writeframesraw(
                sample_bytes
                * channels
            )

    return output_path


def create_test_mp3(
    wav_path: Path,
    mp3_path: Path,
) -> Path:
    """Convert a generated WAV fixture to MP3."""

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            str(mp3_path),
        ],
        check=True,
    )

    return mp3_path


def create_test_mp4(
    wav_path: Path,
    mp4_path: Path,
) -> Path:
    """Create a small MP4 containing video and audio."""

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
            "color=c=black:s=320x240:r=25:d=2",
            "-i",
            str(wav_path),
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(mp4_path),
        ],
        check=True,
    )

    return mp4_path


def create_video_without_audio(
    mp4_path: Path,
) -> Path:
    """Create a video-only MP4."""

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
            "color=c=black:s=320x240:r=25:d=2",
            "-an",
            "-c:v",
            "mpeg4",
            str(mp4_path),
        ],
        check=True,
    )

    return mp4_path


@pytest.fixture
def settings(
    tmp_path: Path,
) -> Settings:
    return Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        max_file_size_mb=20,
        max_media_duration_seconds=30,
    )


@pytest.fixture
def service(
    settings: Settings,
) -> FFmpegService:
    return FFmpegService(
        settings=settings
    )


def test_ffmpeg_is_available(
    service: FFmpegService,
) -> None:
    service.check_availability()

    versions = service.get_versions()

    assert "ffmpeg" in versions
    assert "ffprobe" in versions
    assert versions["ffmpeg"].startswith(
        "ffmpeg version"
    )


def test_inspect_wav(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    wav_path = create_test_wav(
        tmp_path / "input.wav"
    )

    metadata = service.inspect_media(
        wav_path
    )

    assert metadata.audio_stream_present
    assert not metadata.video_stream_present
    assert metadata.audio_stream is not None
    assert (
        metadata.audio_stream.sample_rate_hz
        == 44_100
    )
    assert metadata.audio_stream.channels == 2
    assert metadata.duration_seconds == pytest.approx(
        2.0,
        abs=0.1,
    )


def test_convert_wav_to_standard_format(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    input_path = create_test_wav(
        tmp_path / "input.wav",
        sample_rate_hz=44_100,
        channels=2,
    )

    output_path = (
        tmp_path
        / "standardized.wav"
    )

    result = service.convert_to_standard_wav(
        input_path,
        output_path,
    )

    assert result.output_path.is_file()
    assert result.sample_rate_hz == 16_000
    assert result.channels == 1
    assert result.sample_width_bits == 16
    assert result.codec_name == "pcm_s16le"

    output_stream = (
        result.output_metadata.audio_stream
    )

    assert output_stream is not None
    assert output_stream.sample_rate_hz == 16_000
    assert output_stream.channels == 1
    assert output_stream.codec_name == "pcm_s16le"


def test_convert_mp3_to_standard_wav(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    input_wav = create_test_wav(
        tmp_path / "source.wav"
    )

    input_mp3 = create_test_mp3(
        input_wav,
        tmp_path / "source.mp3",
    )

    result = service.convert_to_standard_wav(
        input_mp3,
        tmp_path / "converted.wav",
    )

    assert result.output_path.is_file()
    assert (
        result.output_metadata.audio_stream
        is not None
    )
    assert (
        result.output_metadata.audio_stream.sample_rate_hz
        == 16_000
    )


def test_extract_audio_from_mp4(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    input_wav = create_test_wav(
        tmp_path / "source.wav"
    )

    input_mp4 = create_test_mp4(
        input_wav,
        tmp_path / "source.mp4",
    )

    result = service.extract_audio_from_video(
        input_mp4,
        tmp_path / "extracted.wav",
    )

    assert result.input_metadata.video_stream_present
    assert result.input_metadata.audio_stream_present
    assert not result.output_metadata.video_stream_present
    assert result.output_path.is_file()


def test_video_without_audio_is_rejected(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    video_path = create_video_without_audio(
        tmp_path / "video_only.mp4"
    )

    with pytest.raises(
        AudioStreamNotFoundError
    ):
        service.convert_to_standard_wav(
            video_path,
            tmp_path / "output.wav",
        )


def test_extract_audio_requires_video_stream(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    audio_path = create_test_wav(
        tmp_path / "audio.wav"
    )

    with pytest.raises(
        MediaInspectionError
    ):
        service.extract_audio_from_video(
            audio_path,
            tmp_path / "output.wav",
        )


def test_unsupported_local_extension_is_rejected(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    text_file = (
        tmp_path
        / "not_media.txt"
    )
    text_file.write_text(
        "not media",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError
    ):
        service.inspect_media(
            text_file
        )


def test_duration_limit_is_enforced(
    tmp_path: Path,
) -> None:
    limited_settings = Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        max_file_size_mb=20,
        max_media_duration_seconds=1,
        min_usable_speech_seconds=0.5,
    )

    limited_service = FFmpegService(
        settings=limited_settings
    )

    wav_path = create_test_wav(
        tmp_path / "long.wav",
        duration_seconds=2.0,
    )

    with pytest.raises(
        MediaDurationError
    ):
        limited_service.inspect_media(
            wav_path
        )


def test_output_requires_wav_extension(
    service: FFmpegService,
    tmp_path: Path,
) -> None:
    input_path = create_test_wav(
        tmp_path / "input.wav"
    )

    with pytest.raises(AudioConversionError):
        service.convert_to_standard_wav(
            input_path,
            tmp_path / "invalid.mp3",
        )