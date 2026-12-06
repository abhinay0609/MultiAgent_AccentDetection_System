"""FFmpeg and ffprobe integration for Agent 1.

Responsibilities:

- Confirm that ffmpeg and ffprobe are installed.
- Inspect local WAV, MP3 and MP4 media.
- Confirm that an audio stream exists.
- Extract audio from video.
- Convert audio or video to the standard internal format:
    - WAV
    - 16 kHz
    - mono
    - 16-bit PCM
    - pcm_s16le codec
- Verify that the converted audio matches the required format.

This service handles local files only. Agent 1 downloads supported
public URLs before passing the resulting file to this service.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.settings import Settings, get_settings
from src.utils.files import (
    get_file_extension,
    validate_file_exists,
    validate_file_size,
    validate_supported_input,
)


class FFmpegServiceError(RuntimeError):
    """Base exception raised by the FFmpeg service."""


class FFmpegNotAvailableError(FFmpegServiceError):
    """Raised when FFmpeg or ffprobe cannot be found."""


class MediaInspectionError(FFmpegServiceError):
    """Raised when the media cannot be inspected."""


class AudioStreamNotFoundError(MediaInspectionError):
    """Raised when the media does not contain an audio stream."""


class MediaDurationError(MediaInspectionError):
    """Raised when media duration is missing, invalid, or unsupported."""


class AudioConversionError(FFmpegServiceError):
    """Raised when audio conversion fails."""


class ConvertedAudioVerificationError(FFmpegServiceError):
    """Raised when converted audio does not meet the internal standard."""


@dataclass(frozen=True, slots=True)
class AudioStreamInfo:
    """Technical information for the selected audio stream."""

    stream_index: int
    codec_name: str | None
    codec_long_name: str | None
    sample_rate_hz: int | None
    channels: int | None
    channel_layout: str | None
    bit_rate: int | None
    duration_seconds: float | None


@dataclass(frozen=True, slots=True)
class VideoStreamInfo:
    """Technical information for the first video stream."""

    stream_index: int
    codec_name: str | None
    codec_long_name: str | None
    width: int | None
    height: int | None
    bit_rate: int | None
    duration_seconds: float | None


@dataclass(frozen=True, slots=True)
class MediaProbeResult:
    """Normalized media information returned by ffprobe."""

    media_path: Path
    file_extension: str
    file_size_bytes: int

    container_format: str | None
    container_format_long_name: str | None
    duration_seconds: float
    overall_bit_rate: int | None

    audio_stream_present: bool
    video_stream_present: bool

    audio_stream: AudioStreamInfo | None
    video_stream: VideoStreamInfo | None

    raw_probe_data: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AudioConversionResult:
    """Result returned after conversion and verification."""

    input_path: Path
    output_path: Path

    input_metadata: MediaProbeResult
    output_metadata: MediaProbeResult

    sample_rate_hz: int
    channels: int
    sample_width_bits: int
    codec_name: str
    duration_seconds: float


def _safe_int(
    value: Any,
) -> int | None:
    """Convert an ffprobe value to integer when possible."""

    if value in {
        None,
        "",
        "N/A",
    }:
        return None

    try:
        return int(value)
    except (
        TypeError,
        ValueError,
    ):
        return None


def _safe_float(
    value: Any,
) -> float | None:
    """Convert an ffprobe value to float when possible."""

    if value in {
        None,
        "",
        "N/A",
    }:
        return None

    try:
        return float(value)
    except (
        TypeError,
        ValueError,
    ):
        return None


class FFmpegService:
    """Inspect and standardize media using FFmpeg and ffprobe."""

    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.ffmpeg_executable = shutil.which(
            "ffmpeg"
        )
        self.ffprobe_executable = shutil.which(
            "ffprobe"
        )

    # =====================================================
    # External-tool checks
    # =====================================================

    def check_availability(
        self,
    ) -> None:
        """Confirm that ffmpeg and ffprobe are available."""

        missing_tools: list[str] = []

        if self.ffmpeg_executable is None:
            missing_tools.append(
                "ffmpeg"
            )

        if self.ffprobe_executable is None:
            missing_tools.append(
                "ffprobe"
            )

        if missing_tools:
            raise FFmpegNotAvailableError(
                "Required executable(s) not found: "
                + ", ".join(missing_tools)
                + ". Install FFmpeg and restart the terminal."
            )

    def get_versions(
        self,
    ) -> dict[str, str]:
        """Return the first version line for FFmpeg and ffprobe."""

        self.check_availability()

        versions: dict[str, str] = {}

        for tool_name, executable in (
            (
                "ffmpeg",
                self.ffmpeg_executable,
            ),
            (
                "ffprobe",
                self.ffprobe_executable,
            ),
        ):
            result = self._run_command(
                [
                    str(executable),
                    "-version",
                ],
                timeout_seconds=30,
            )

            first_line = (
                result.stdout
                .strip()
                .splitlines()[0]
                if result.stdout.strip()
                else "unknown"
            )

            versions[tool_name] = first_line

        return versions

    # =====================================================
    # Media inspection
    # =====================================================

    def inspect_media(
        self,
        media_path: str | Path,
        *,
        enforce_input_extension: bool = True,
        enforce_limits: bool = True,
    ) -> MediaProbeResult:
        """Inspect a local media file using ffprobe.

        Parameters
        ----------
        media_path:
            Local WAV, MP3 or MP4 path.

        enforce_input_extension:
            If True, only configured local input formats are accepted.
            Set to False when verifying the generated WAV output.

        enforce_limits:
            If True, apply configured file-size and duration limits.
            Set to False when examining internal output files.
        """

        self.check_availability()

        resolved_path = validate_file_exists(
            media_path
        )

        if enforce_input_extension:
            validate_supported_input(
                resolved_path
            )

        if enforce_limits:
            file_size_bytes = validate_file_size(
                resolved_path,
                self.settings.max_file_size_bytes,
            )
        else:
            file_size_bytes = (
                resolved_path.stat().st_size
            )

            if file_size_bytes <= 0:
                raise MediaInspectionError(
                    "Media file is empty."
                )

        command = [
            str(self.ffprobe_executable),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(resolved_path),
        ]

        result = self._run_command(
            command,
            timeout_seconds=self.settings.url_request_timeout_seconds,
        )

        try:
            probe_data = json.loads(
                result.stdout
            )
        except json.JSONDecodeError as error:
            raise MediaInspectionError(
                "ffprobe returned invalid JSON."
            ) from error

        if not isinstance(
            probe_data,
            dict,
        ):
            raise MediaInspectionError(
                "ffprobe returned an unexpected result."
            )

        streams = probe_data.get(
            "streams",
            [],
        )
        format_data = probe_data.get(
            "format",
            {},
        )

        if not isinstance(
            streams,
            list,
        ):
            raise MediaInspectionError(
                "ffprobe stream output is invalid."
            )

        if not isinstance(
            format_data,
            dict,
        ):
            format_data = {}

        audio_stream_data = next(
            (
                stream
                for stream in streams
                if stream.get(
                    "codec_type"
                )
                == "audio"
            ),
            None,
        )

        video_stream_data = next(
            (
                stream
                for stream in streams
                if stream.get(
                    "codec_type"
                )
                == "video"
            ),
            None,
        )

        duration_seconds = (
            self._extract_duration(
                format_data=format_data,
                streams=streams,
            )
        )

        if duration_seconds <= 0:
            raise MediaDurationError(
                "Media duration is zero or invalid."
            )

        if (
            enforce_limits
            and duration_seconds
            > self.settings.max_media_duration_seconds
        ):
            raise MediaDurationError(
                "Media duration "
                f"{duration_seconds:.2f} seconds exceeds "
                "the configured maximum of "
                f"{self.settings.max_media_duration_seconds} seconds."
            )

        audio_stream = (
            self._parse_audio_stream(
                audio_stream_data
            )
            if audio_stream_data
            else None
        )

        video_stream = (
            self._parse_video_stream(
                video_stream_data
            )
            if video_stream_data
            else None
        )

        return MediaProbeResult(
            media_path=resolved_path,
            file_extension=get_file_extension(
                resolved_path
            ),
            file_size_bytes=file_size_bytes,
            container_format=format_data.get(
                "format_name"
            ),
            container_format_long_name=format_data.get(
                "format_long_name"
            ),
            duration_seconds=duration_seconds,
            overall_bit_rate=_safe_int(
                format_data.get(
                    "bit_rate"
                )
            ),
            audio_stream_present=(
                audio_stream is not None
            ),
            video_stream_present=(
                video_stream is not None
            ),
            audio_stream=audio_stream,
            video_stream=video_stream,
            raw_probe_data=probe_data,
        )

    def require_audio_stream(
        self,
        metadata: MediaProbeResult,
    ) -> AudioStreamInfo:
        """Return audio metadata or raise when no audio exists."""

        if (
            not metadata.audio_stream_present
            or metadata.audio_stream is None
        ):
            raise AudioStreamNotFoundError(
                "The media does not contain a usable audio stream."
            )

        return metadata.audio_stream

    # =====================================================
    # Audio conversion
    # =====================================================

    def convert_to_standard_wav(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        overwrite: bool = True,
    ) -> AudioConversionResult:
        """Convert WAV, MP3 or MP4 into the standard internal WAV.

        Standard output:

        - 16 kHz
        - mono
        - 16-bit PCM
        - pcm_s16le codec
        """

        self.check_availability()

        input_metadata = self.inspect_media(
            input_path,
            enforce_input_extension=True,
            enforce_limits=True,
        )

        self.require_audio_stream(
            input_metadata
        )

        resolved_output_path = (
            Path(output_path)
            .expanduser()
            .resolve()
        )

        if (
            resolved_output_path.suffix.lower()
            != ".wav"
        ):
            raise AudioConversionError(
                "The standardized output path must use "
                "the .wav extension."
            )

        resolved_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if (
            resolved_output_path.exists()
            and not overwrite
        ):
            raise FileExistsError(
                "Output file already exists: "
                f"{resolved_output_path}"
            )

        command = [
            str(self.ffmpeg_executable),
            "-y" if overwrite else "-n",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_metadata.media_path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            str(
                self.settings.audio_channels
            ),
            "-ar",
            str(
                self.settings.audio_sample_rate
            ),
            "-c:a",
            self.settings.audio_codec,
            "-f",
            "wav",
            str(resolved_output_path),
        ]

        try:
            self._run_command(
                command,
                timeout_seconds=self._conversion_timeout(
                    input_metadata.duration_seconds
                ),
            )
        except FFmpegServiceError:
            resolved_output_path.unlink(
                missing_ok=True
            )
            raise

        if not resolved_output_path.exists():
            raise AudioConversionError(
                "FFmpeg completed but did not create "
                "the output WAV file."
            )

        if resolved_output_path.stat().st_size <= 0:
            resolved_output_path.unlink(
                missing_ok=True
            )

            raise AudioConversionError(
                "The converted WAV file is empty."
            )

        output_metadata = self.verify_standardized_audio(
            resolved_output_path,
            expected_input_duration_seconds=(
                input_metadata.duration_seconds
            ),
        )

        return AudioConversionResult(
            input_path=input_metadata.media_path,
            output_path=resolved_output_path,
            input_metadata=input_metadata,
            output_metadata=output_metadata,
            sample_rate_hz=(
                self.settings.audio_sample_rate
            ),
            channels=(
                self.settings.audio_channels
            ),
            sample_width_bits=(
                self.settings.audio_sample_width_bits
            ),
            codec_name=(
                self.settings.audio_codec
            ),
            duration_seconds=(
                output_metadata.duration_seconds
            ),
        )

    def extract_audio_from_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        *,
        overwrite: bool = True,
    ) -> AudioConversionResult:
        """Validate a video input and extract its first audio stream."""

        video_metadata = self.inspect_media(
            video_path,
            enforce_input_extension=True,
            enforce_limits=True,
        )

        if not video_metadata.video_stream_present:
            raise MediaInspectionError(
                "The supplied media does not contain a video stream."
            )

        return self.convert_to_standard_wav(
            input_path=video_path,
            output_path=output_path,
            overwrite=overwrite,
        )

    # =====================================================
    # Output verification
    # =====================================================

    def verify_standardized_audio(
        self,
        audio_path: str | Path,
        *,
        expected_input_duration_seconds: float | None = None,
    ) -> MediaProbeResult:
        """Verify generated audio against the standard format."""

        output_metadata = self.inspect_media(
            audio_path,
            enforce_input_extension=False,
            enforce_limits=False,
        )

        stream = self.require_audio_stream(
            output_metadata
        )

        if output_metadata.file_extension != ".wav":
            raise ConvertedAudioVerificationError(
                "Converted file is not a WAV file."
            )

        if (
            stream.sample_rate_hz
            != self.settings.audio_sample_rate
        ):
            raise ConvertedAudioVerificationError(
                "Converted audio has sample rate "
                f"{stream.sample_rate_hz}; expected "
                f"{self.settings.audio_sample_rate} Hz."
            )

        if (
            stream.channels
            != self.settings.audio_channels
        ):
            raise ConvertedAudioVerificationError(
                "Converted audio has "
                f"{stream.channels} channel(s); expected "
                f"{self.settings.audio_channels}."
            )

        if (
            stream.codec_name
            != self.settings.audio_codec
        ):
            raise ConvertedAudioVerificationError(
                "Converted audio codec is "
                f"'{stream.codec_name}'; expected "
                f"'{self.settings.audio_codec}'."
            )

        if output_metadata.video_stream_present:
            raise ConvertedAudioVerificationError(
                "Standardized audio unexpectedly contains "
                "a video stream."
            )

        if expected_input_duration_seconds is not None:
            duration_difference = abs(
                output_metadata.duration_seconds
                - expected_input_duration_seconds
            )

            allowed_difference_seconds = max(
                0.25,
                expected_input_duration_seconds
                * 0.01,
            )

            if (
                duration_difference
                > allowed_difference_seconds
            ):
                raise ConvertedAudioVerificationError(
                    "Converted audio duration differs too much "
                    "from the original media. "
                    f"Input: {expected_input_duration_seconds:.3f}s, "
                    f"output: {output_metadata.duration_seconds:.3f}s."
                )

        return output_metadata

    # =====================================================
    # Internal helpers
    # =====================================================

    def _run_command(
        self,
        command: list[str],
        *,
        timeout_seconds: int,
    ) -> subprocess.CompletedProcess:
        """Run an FFmpeg-family command and normalize failures."""

        startup_info = None

        if os.name == "nt":
            startup_info = subprocess.STARTUPINFO()
            startup_info.dwFlags |= (
                subprocess.STARTF_USESHOWWINDOW
            )

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds,
                startupinfo=startup_info,
            )
        except subprocess.TimeoutExpired as error:
            raise FFmpegServiceError(
                "Media command timed out after "
                f"{timeout_seconds} seconds."
            ) from error
        except OSError as error:
            raise FFmpegServiceError(
                "Unable to execute media command."
            ) from error

        if result.returncode != 0:
            error_message = (
                result.stderr.strip()
                or result.stdout.strip()
                or "Unknown FFmpeg error."
            )

            raise FFmpegServiceError(
                "Media command failed: "
                f"{error_message}"
            )

        return result

    @staticmethod
    def _extract_duration(
        *,
        format_data: dict[str, Any],
        streams: list[dict[str, Any]],
    ) -> float:
        """Extract duration from format first, then stream metadata."""

        format_duration = _safe_float(
            format_data.get(
                "duration"
            )
        )

        if (
            format_duration is not None
            and format_duration > 0
        ):
            return format_duration

        stream_durations = [
            duration
            for stream in streams
            if (
                duration := _safe_float(
                    stream.get(
                        "duration"
                    )
                )
            )
            is not None
            and duration > 0
        ]

        if stream_durations:
            return max(
                stream_durations
            )

        raise MediaDurationError(
            "ffprobe could not determine media duration."
        )

    @staticmethod
    def _parse_audio_stream(
        stream: dict[str, Any],
    ) -> AudioStreamInfo:
        """Normalize the first audio stream."""

        return AudioStreamInfo(
            stream_index=(
                _safe_int(
                    stream.get(
                        "index"
                    )
                )
                or 0
            ),
            codec_name=stream.get(
                "codec_name"
            ),
            codec_long_name=stream.get(
                "codec_long_name"
            ),
            sample_rate_hz=_safe_int(
                stream.get(
                    "sample_rate"
                )
            ),
            channels=_safe_int(
                stream.get(
                    "channels"
                )
            ),
            channel_layout=stream.get(
                "channel_layout"
            ),
            bit_rate=_safe_int(
                stream.get(
                    "bit_rate"
                )
            ),
            duration_seconds=_safe_float(
                stream.get(
                    "duration"
                )
            ),
        )

    @staticmethod
    def _parse_video_stream(
        stream: dict[str, Any],
    ) -> VideoStreamInfo:
        """Normalize the first video stream."""

        return VideoStreamInfo(
            stream_index=(
                _safe_int(
                    stream.get(
                        "index"
                    )
                )
                or 0
            ),
            codec_name=stream.get(
                "codec_name"
            ),
            codec_long_name=stream.get(
                "codec_long_name"
            ),
            width=_safe_int(
                stream.get(
                    "width"
                )
            ),
            height=_safe_int(
                stream.get(
                    "height"
                )
            ),
            bit_rate=_safe_int(
                stream.get(
                    "bit_rate"
                )
            ),
            duration_seconds=_safe_float(
                stream.get(
                    "duration"
                )
            ),
        )

    @staticmethod
    def _conversion_timeout(
        duration_seconds: float,
    ) -> int:
        """Calculate a practical timeout for local conversion."""

        return max(
            60,
            min(
                1_800,
                int(
                    duration_seconds
                    * 3
                )
                + 30,
            ),
        )