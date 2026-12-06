"""Energy-based speech detection service for Agent 1.

Version 1 uses deterministic energy-based detection with librosa.

Responsibilities:

- Load standardized WAV audio.
- Confirm expected sample rate and mono channel.
- Detect non-silent regions.
- Remove extremely short sound bursts.
- Merge speech regions separated by short gaps.
- Calculate usable speech and silence duration.
- Calculate RMS energy and peak amplitude.
- Detect possible clipping.
- Produce structured SpeechSegment and AudioQuality results.

Important limitation:

This implementation detects active audio regions, not speech semantics.
Music, loud background sounds, and other non-speech audio may be marked
as speech. Silero VAD can replace the detection backend later while
preserving the same service output.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.config.settings import Settings, get_settings
from src.schemas.media import AudioQuality, SpeechSegment
from src.utils.files import validate_file_exists


class VADServiceError(RuntimeError):
    """Base exception raised by the VAD service."""


class AudioLoadingError(VADServiceError):
    """Raised when an audio file cannot be loaded."""


class InvalidAudioFormatError(VADServiceError):
    """Raised when input audio does not match expected requirements."""


class SpeechDetectionError(VADServiceError):
    """Raised when speech-region detection fails."""


@dataclass(frozen=True, slots=True)
class VADConfiguration:
    """Configuration for energy-based speech detection."""

    top_db: float = 30.0

    frame_length: int = 2_048

    hop_length: int = 512

    minimum_segment_duration_seconds: float = 0.30

    merge_gap_seconds: float = 0.40

    clipping_threshold: float = 0.99

    excessive_silence_ratio: float = 0.70

    moderate_silence_ratio: float = 0.45

    low_energy_rms_threshold: float = 0.005

    high_clipping_sample_ratio: float = 0.01


@dataclass(frozen=True, slots=True)
class LoadedAudio:
    """Validated audio waveform and technical metadata."""

    path: Path

    waveform: np.ndarray

    sample_rate_hz: int

    channels: int

    sample_count: int

    duration_seconds: float


@dataclass(frozen=True, slots=True)
class VADResult:
    """Complete speech-detection result."""

    audio_path: Path

    segments: list[SpeechSegment]

    audio_quality: AudioQuality

    sample_rate_hz: int

    sample_count: int


class VADService:
    """Detect active speech regions using energy-based analysis."""

    def __init__(
        self,
        settings: Settings | None = None,
        configuration: VADConfiguration | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.configuration = (
            configuration
            or VADConfiguration()
        )

        self._validate_configuration()

    # =====================================================
    # Public methods
    # =====================================================

    def analyze(
        self,
        audio_path: str | Path,
    ) -> VADResult:
        """Analyze a standardized WAV file.

        Returns detected speech segments and audio-quality measurements.
        """

        loaded_audio = self.load_audio(
            audio_path
        )

        raw_intervals = self.detect_active_intervals(
            loaded_audio.waveform,
            loaded_audio.sample_rate_hz,
        )

        filtered_intervals = (
            self.filter_short_intervals(
                raw_intervals,
                loaded_audio.sample_rate_hz,
            )
        )

        merged_intervals = (
            self.merge_nearby_intervals(
                filtered_intervals,
                loaded_audio.sample_rate_hz,
            )
        )

        segments = self.create_speech_segments(
            merged_intervals,
            loaded_audio.sample_rate_hz,
        )

        audio_quality = self.calculate_audio_quality(
            loaded_audio=loaded_audio,
            segments=segments,
        )

        return VADResult(
            audio_path=loaded_audio.path,
            segments=segments,
            audio_quality=audio_quality,
            sample_rate_hz=(
                loaded_audio.sample_rate_hz
            ),
            sample_count=loaded_audio.sample_count,
        )

    def load_audio(
        self,
        audio_path: str | Path,
    ) -> LoadedAudio:
        """Load and validate a standardized WAV file."""

        resolved_path = validate_file_exists(
            audio_path
        )

        if resolved_path.suffix.lower() != ".wav":
            raise InvalidAudioFormatError(
                "VAD input must be a WAV file."
            )

        try:
            file_info = sf.info(
                str(resolved_path)
            )
        except Exception as error:
            raise AudioLoadingError(
                "Unable to inspect the WAV file."
            ) from error

        if (
            file_info.samplerate
            != self.settings.audio_sample_rate
        ):
            raise InvalidAudioFormatError(
                "Unexpected audio sample rate: "
                f"{file_info.samplerate} Hz. Expected "
                f"{self.settings.audio_sample_rate} Hz."
            )

        if (
            file_info.channels
            != self.settings.audio_channels
        ):
            raise InvalidAudioFormatError(
                "Unexpected audio channel count: "
                f"{file_info.channels}. Expected "
                f"{self.settings.audio_channels}."
            )

        try:
            waveform, sample_rate_hz = sf.read(
                str(resolved_path),
                dtype="float32",
                always_2d=False,
            )
        except Exception as error:
            raise AudioLoadingError(
                "Unable to read the WAV file."
            ) from error

        waveform = np.asarray(
            waveform,
            dtype=np.float32,
        )

        if waveform.ndim != 1:
            raise InvalidAudioFormatError(
                "VAD input must contain one mono audio channel."
            )

        if waveform.size == 0:
            raise AudioLoadingError(
                "Loaded audio is empty."
            )

        if not np.isfinite(
            waveform
        ).all():
            raise AudioLoadingError(
                "Audio contains NaN or infinite values."
            )

        sample_count = int(
            waveform.size
        )

        duration_seconds = (
            sample_count
            / sample_rate_hz
        )

        if duration_seconds <= 0:
            raise AudioLoadingError(
                "Audio duration is invalid."
            )

        return LoadedAudio(
            path=resolved_path,
            waveform=waveform,
            sample_rate_hz=int(
                sample_rate_hz
            ),
            channels=int(
                file_info.channels
            ),
            sample_count=sample_count,
            duration_seconds=float(
                duration_seconds
            ),
        )

    def detect_active_intervals(
        self,
        waveform: np.ndarray,
        sample_rate_hz: int,
    ) -> list[tuple[int, int]]:
        """Detect active audio intervals using librosa.effects.split."""

        if waveform.size == 0:
            raise SpeechDetectionError(
                "Cannot detect speech in empty audio."
            )

        if not np.any(waveform):
            return []

        try:
            intervals = librosa.effects.split(
                waveform,
                top_db=self.configuration.top_db,
                frame_length=(
                    self.configuration.frame_length
                ),
                hop_length=(
                    self.configuration.hop_length
                ),
            )
        except Exception as error:
            raise SpeechDetectionError(
                "Energy-based speech detection failed."
            ) from error

        normalized_intervals: list[
            tuple[int, int]
        ] = []

        maximum_sample = int(
            waveform.size
        )

        for start_sample, end_sample in intervals:
            normalized_start = max(
                0,
                int(start_sample),
            )

            normalized_end = min(
                maximum_sample,
                int(end_sample),
            )

            if (
                normalized_end
                > normalized_start
            ):
                normalized_intervals.append(
                    (
                        normalized_start,
                        normalized_end,
                    )
                )

        return normalized_intervals

    def filter_short_intervals(
        self,
        intervals: list[tuple[int, int]],
        sample_rate_hz: int,
    ) -> list[tuple[int, int]]:
        """Remove very short active-audio bursts."""

        minimum_samples = int(
            self.configuration
            .minimum_segment_duration_seconds
            * sample_rate_hz
        )

        return [
            (
                start_sample,
                end_sample,
            )
            for start_sample, end_sample
            in intervals
            if (
                end_sample
                - start_sample
            )
            >= minimum_samples
        ]

    def merge_nearby_intervals(
        self,
        intervals: list[tuple[int, int]],
        sample_rate_hz: int,
    ) -> list[tuple[int, int]]:
        """Merge intervals separated by short pauses."""

        if not intervals:
            return []

        sorted_intervals = sorted(
            intervals,
            key=lambda interval: (
                interval[0]
            ),
        )

        maximum_gap_samples = int(
            self.configuration
            .merge_gap_seconds
            * sample_rate_hz
        )

        merged_intervals: list[
            tuple[int, int]
        ] = []

        current_start, current_end = (
            sorted_intervals[0]
        )

        for next_start, next_end in (
            sorted_intervals[1:]
        ):
            gap_samples = (
                next_start
                - current_end
            )

            if (
                gap_samples
                <= maximum_gap_samples
            ):
                current_end = max(
                    current_end,
                    next_end,
                )
            else:
                merged_intervals.append(
                    (
                        current_start,
                        current_end,
                    )
                )

                current_start = next_start
                current_end = next_end

        merged_intervals.append(
            (
                current_start,
                current_end,
            )
        )

        return merged_intervals

    def create_speech_segments(
        self,
        intervals: list[tuple[int, int]],
        sample_rate_hz: int,
    ) -> list[SpeechSegment]:
        """Convert sample intervals into structured segments."""

        speech_segments: list[
            SpeechSegment
        ] = []

        for segment_index, (
            start_sample,
            end_sample,
        ) in enumerate(
            intervals,
            start=1,
        ):
            start_seconds = (
                start_sample
                / sample_rate_hz
            )

            end_seconds = (
                end_sample
                / sample_rate_hz
            )

            duration_seconds = (
                end_seconds
                - start_seconds
            )

            speech_segments.append(
                SpeechSegment(
                    segment_id=(
                        f"SEG-{segment_index:04d}"
                    ),
                    start_seconds=round(
                        start_seconds,
                        3,
                    ),
                    end_seconds=round(
                        end_seconds,
                        3,
                    ),
                    duration_seconds=round(
                        duration_seconds,
                        3,
                    ),
                    speech_probability=None,
                    usable=True,
                    exclusion_reason=None,
                )
            )

        return speech_segments

    def calculate_audio_quality(
        self,
        *,
        loaded_audio: LoadedAudio,
        segments: list[SpeechSegment],
    ) -> AudioQuality:
        """Calculate technical quality and suitability measurements."""

        waveform = (
            loaded_audio.waveform
        )

        total_duration_seconds = (
            loaded_audio.duration_seconds
        )

        usable_speech_seconds = sum(
            segment.duration_seconds
            for segment in segments
            if segment.usable
        )

        usable_speech_seconds = min(
            usable_speech_seconds,
            total_duration_seconds,
        )

        silence_duration_seconds = max(
            0.0,
            total_duration_seconds
            - usable_speech_seconds,
        )

        if total_duration_seconds > 0:
            speech_ratio = (
                usable_speech_seconds
                / total_duration_seconds
            )

            silence_ratio = (
                silence_duration_seconds
                / total_duration_seconds
            )
        else:
            speech_ratio = 0.0
            silence_ratio = 1.0

        average_rms_energy = self._calculate_rms(
            waveform
        )

        absolute_waveform = np.abs(
            waveform
        )

        peak_amplitude = float(
            np.max(
                absolute_waveform
            )
        )

        clipping_sample_ratio = float(
            np.mean(
                absolute_waveform
                >= self.configuration
                .clipping_threshold
            )
        )

        clipping_detected = (
            clipping_sample_ratio
            >= self.configuration
            .high_clipping_sample_ratio
        )

        excessive_silence_detected = (
            silence_ratio
            >= self.configuration
            .excessive_silence_ratio
        )

        speech_detected = (
            usable_speech_seconds
            > 0
            and bool(segments)
        )

        quality_label = (
            self._determine_quality_label(
                speech_detected=(
                    speech_detected
                ),
                usable_speech_seconds=(
                    usable_speech_seconds
                ),
                silence_ratio=(
                    silence_ratio
                ),
                average_rms_energy=(
                    average_rms_energy
                ),
                clipping_detected=(
                    clipping_detected
                ),
            )
        )

        background_noise_level = (
            self._estimate_noise_level(
                waveform=waveform,
                segments=segments,
                sample_rate_hz=(
                    loaded_audio
                    .sample_rate_hz
                ),
            )
        )

        quality_score = (
            self._calculate_quality_score(
                speech_detected=(
                    speech_detected
                ),
                usable_speech_seconds=(
                    usable_speech_seconds
                ),
                silence_ratio=(
                    silence_ratio
                ),
                average_rms_energy=(
                    average_rms_energy
                ),
                clipping_detected=(
                    clipping_detected
                ),
            )
        )

        return AudioQuality(
            speech_detected=speech_detected,
            total_duration_seconds=round(
                total_duration_seconds,
                3,
            ),
            usable_speech_seconds=round(
                usable_speech_seconds,
                3,
            ),
            speech_ratio=round(
                speech_ratio,
                4,
            ),
            silence_duration_seconds=round(
                silence_duration_seconds,
                3,
            ),
            silence_ratio=round(
                silence_ratio,
                4,
            ),
            average_rms_energy=round(
                average_rms_energy,
                6,
            ),
            peak_amplitude=round(
                min(
                    peak_amplitude,
                    1.0,
                ),
                6,
            ),
            clipping_detected=(
                clipping_detected
            ),
            excessive_silence_detected=(
                excessive_silence_detected
            ),
            possible_multiple_speakers=False,
            background_noise_level=(
                background_noise_level
            ),
            quality_label=quality_label,
            quality_score=round(
                quality_score,
                4,
            ),
        )

    # =====================================================
    # Internal helpers
    # =====================================================

    def _validate_configuration(
        self,
    ) -> None:
        """Validate energy-VAD configuration."""

        if (
            self.configuration.top_db
            <= 0
        ):
            raise ValueError(
                "top_db must be greater than zero."
            )

        if (
            self.configuration.frame_length
            <= 0
        ):
            raise ValueError(
                "frame_length must be greater than zero."
            )

        if (
            self.configuration.hop_length
            <= 0
        ):
            raise ValueError(
                "hop_length must be greater than zero."
            )

        if (
            self.configuration
            .minimum_segment_duration_seconds
            <= 0
        ):
            raise ValueError(
                "minimum_segment_duration_seconds "
                "must be greater than zero."
            )

        if (
            self.configuration
            .merge_gap_seconds
            < 0
        ):
            raise ValueError(
                "merge_gap_seconds cannot be negative."
            )

    @staticmethod
    def _calculate_rms(
        waveform: np.ndarray,
    ) -> float:
        """Calculate root-mean-square audio energy."""

        return float(
            np.sqrt(
                np.mean(
                    np.square(
                        waveform,
                        dtype=np.float64,
                    )
                )
            )
        )

    def _determine_quality_label(
        self,
        *,
        speech_detected: bool,
        usable_speech_seconds: float,
        silence_ratio: float,
        average_rms_energy: float,
        clipping_detected: bool,
    ) -> str:
        """Assign a simple technical quality label."""

        if not speech_detected:
            return "poor"

        if (
            usable_speech_seconds
            < self.settings
            .min_usable_speech_seconds
        ):
            return "poor"

        if clipping_detected:
            return "poor"

        if (
            silence_ratio
            >= self.configuration
            .excessive_silence_ratio
        ):
            return "poor"

        if (
            average_rms_energy
            < self.configuration
            .low_energy_rms_threshold
        ):
            return "poor"

        if (
            silence_ratio
            >= self.configuration
            .moderate_silence_ratio
        ):
            return "moderate"

        return "good"

    def _estimate_noise_level(
        self,
        *,
        waveform: np.ndarray,
        segments: list[SpeechSegment],
        sample_rate_hz: int,
    ) -> str:
        """Estimate background noise from non-speech regions.

        This is a lightweight heuristic, not a calibrated SNR estimate.
        """

        if waveform.size == 0:
            return "unknown"

        speech_mask = np.zeros(
            waveform.size,
            dtype=bool,
        )

        for segment in segments:
            start_sample = max(
                0,
                int(
                    segment.start_seconds
                    * sample_rate_hz
                ),
            )

            end_sample = min(
                waveform.size,
                int(
                    segment.end_seconds
                    * sample_rate_hz
                ),
            )

            speech_mask[
                start_sample:end_sample
            ] = True

        non_speech_audio = waveform[
            ~speech_mask
        ]

        if non_speech_audio.size < 100:
            return "unknown"

        noise_rms = self._calculate_rms(
            non_speech_audio
        )

        if noise_rms < 0.005:
            return "low"

        if noise_rms < 0.02:
            return "moderate"

        return "high"

    def _calculate_quality_score(
        self,
        *,
        speech_detected: bool,
        usable_speech_seconds: float,
        silence_ratio: float,
        average_rms_energy: float,
        clipping_detected: bool,
    ) -> float:
        """Calculate a transparent heuristic quality score."""

        if not speech_detected:
            return 0.0

        score = 1.0

        if (
            usable_speech_seconds
            < self.settings
            .min_usable_speech_seconds
        ):
            duration_ratio = (
                usable_speech_seconds
                / self.settings
                .min_usable_speech_seconds
            )

            score *= max(
                0.0,
                min(
                    1.0,
                    duration_ratio,
                ),
            )

        score *= max(
            0.0,
            1.0
            - (
                silence_ratio
                * 0.50
            ),
        )

        if (
            average_rms_energy
            < self.configuration
            .low_energy_rms_threshold
        ):
            score *= 0.50

        if clipping_detected:
            score *= 0.40

        return max(
            0.0,
            min(
                1.0,
                score,
            ),
        )