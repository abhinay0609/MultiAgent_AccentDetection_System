"""Deterministic acoustic evidence extraction for Agent 3."""

from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf

from src.schemas.evidence import (
    AcousticEvidence,
    EnergyStatistics,
    PitchStatistics,
)
from src.schemas.media import MediaProcessingResult
from src.schemas.transcription import TranscriptionResult
from src.utils.files import validate_file_exists


class AcousticEvidenceServiceError(RuntimeError):
    """Raised when deterministic evidence extraction fails."""


@dataclass(frozen=True, slots=True)
class AcousticEvidenceConfiguration:
    minimum_pitch_hz: float = 65.0
    maximum_pitch_hz: float = 500.0
    frame_length: int = 2_048
    hop_length: int = 512


class AcousticEvidenceService:
    def __init__(
        self,
        configuration: AcousticEvidenceConfiguration | None = None,
    ) -> None:
        self.configuration = (
            configuration
            or AcousticEvidenceConfiguration()
        )

    def analyze(
        self,
        media_result: MediaProcessingResult,
        transcription_result: TranscriptionResult,
    ) -> AcousticEvidence:
        if media_result.standardized_audio_path is None:
            raise AcousticEvidenceServiceError(
                "Agent 1 did not provide standardized audio."
            )

        if transcription_result.transcription_quality is None:
            raise AcousticEvidenceServiceError(
                "Agent 2 did not provide transcription quality."
            )

        audio_path = validate_file_exists(
            media_result.standardized_audio_path
        )

        try:
            waveform, sample_rate = sf.read(
                audio_path,
                dtype="float32",
                always_2d=False,
            )
        except Exception as error:
            raise AcousticEvidenceServiceError(
                "Unable to load standardized audio."
            ) from error

        waveform = np.asarray(
            waveform,
            dtype=np.float32,
        )

        if waveform.ndim != 1:
            raise AcousticEvidenceServiceError(
                "Acoustic analysis requires mono audio."
            )

        if waveform.size == 0:
            raise AcousticEvidenceServiceError(
                "Audio waveform is empty."
            )

        total_duration = (
            waveform.size
            / sample_rate
        )

        usable_segments = [
            segment
            for segment in transcription_result.segments
            if segment.usable
        ]

        usable_duration = self._covered_duration(
            [
                (
                    segment.start_seconds,
                    segment.end_seconds,
                )
                for segment in usable_segments
            ]
        )

        word_count = sum(
            segment.word_count
            for segment in usable_segments
        )

        speaking_rate = (
            word_count
            / usable_duration
            * 60
            if usable_duration > 0
            else 0.0
        )

        pause_duration = max(
            0.0,
            total_duration
            - usable_duration,
        )

        pause_ratio = (
            pause_duration
            / total_duration
            if total_duration > 0
            else 1.0
        )

        energy = self._energy_statistics(
            waveform
        )

        pitch = self._pitch_statistics(
            waveform,
            sample_rate,
        )

        return AcousticEvidence(
            audio_path=audio_path,
            total_audio_duration_seconds=round(
                total_duration,
                3,
            ),
            usable_speech_duration_seconds=round(
                usable_duration,
                3,
            ),
            clean_chunk_count=len(
                usable_segments
            ),
            total_word_count=word_count,
            speaking_rate_words_per_minute=round(
                speaking_rate,
                2,
            ),
            pause_duration_seconds=round(
                pause_duration,
                3,
            ),
            pause_ratio=round(
                min(
                    1.0,
                    pause_ratio,
                ),
                4,
            ),
            pitch=pitch,
            energy=energy,
        )

    def _energy_statistics(
        self,
        waveform: np.ndarray,
    ) -> EnergyStatistics:
        rms = librosa.feature.rms(
            y=waveform,
            frame_length=(
                self.configuration.frame_length
            ),
            hop_length=(
                self.configuration.hop_length
            ),
        )[0]

        return EnergyStatistics(
            mean_rms=float(
                np.mean(rms)
            ),
            median_rms=float(
                np.median(rms)
            ),
            maximum_rms=float(
                np.max(rms)
            ),
            standard_deviation_rms=float(
                np.std(rms)
            ),
        )

    def _pitch_statistics(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> PitchStatistics:
        try:
            pitches = librosa.yin(
                waveform,
                fmin=(
                    self.configuration
                    .minimum_pitch_hz
                ),
                fmax=(
                    self.configuration
                    .maximum_pitch_hz
                ),
                sr=sample_rate,
                frame_length=(
                    self.configuration
                    .frame_length
                ),
                hop_length=(
                    self.configuration
                    .hop_length
                ),
            )
        except librosa.util.exceptions.ParameterError as error:
            raise AcousticEvidenceServiceError(
                "Unable to extract pitch statistics."
            ) from error

        pitches = np.asarray(
            pitches,
            dtype=np.float64,
        )

        valid = pitches[
            np.isfinite(pitches)
            & (
                pitches
                >= self.configuration
                .minimum_pitch_hz
            )
            & (
                pitches
                <= self.configuration
                .maximum_pitch_hz
            )
        ]

        if valid.size == 0:
            return PitchStatistics()

        return PitchStatistics(
            mean_hz=float(
                np.mean(valid)
            ),
            median_hz=float(
                np.median(valid)
            ),
            minimum_hz=float(
                np.min(valid)
            ),
            maximum_hz=float(
                np.max(valid)
            ),
            standard_deviation_hz=float(
                np.std(valid)
            ),
            voiced_frame_ratio=float(
                valid.size
                / max(
                    1,
                    pitches.size,
                )
            ),
        )

    @staticmethod
    def _covered_duration(
        intervals: list[
            tuple[float, float]
        ],
    ) -> float:
        valid = sorted(
            (
                start,
                end,
            )
            for start, end in intervals
            if end > start
        )

        if not valid:
            return 0.0

        total = 0.0
        current_start, current_end = valid[0]

        for start, end in valid[1:]:
            if start <= current_end:
                current_end = max(
                    current_end,
                    end,
                )
            else:
                total += (
                    current_end
                    - current_start
                )
                current_start, current_end = (
                    start,
                    end,
                )

        total += (
            current_end
            - current_start
        )

        return total