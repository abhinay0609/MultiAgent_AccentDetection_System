"""Transcription service using faster-whisper.

Responsibilities:
- Load and cache faster-whisper small.en
- Use CPU int8 by default
- Detect the spoken language
- Generate timestamped transcript segments
- Preserve segment-level text and decoding diagnostics
- Track no-speech probabilities
- Flag low-confidence or unusable segments
- Calculate overall transcription quality

Agent 1 must provide a standardized WAV file before this service runs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from src.config.settings import Settings, get_settings
from src.schemas.transcription import (
    LanguageDetection,
    TranscriptionQuality,
    TranscriptSegment,
)
from src.utils.files import validate_file_exists


class TranscriptionServiceError(RuntimeError):
    """Base transcription-service error."""


class ASRModelLoadError(TranscriptionServiceError):
    """Raised when faster-whisper cannot load the model."""


class InvalidTranscriptionInputError(TranscriptionServiceError):
    """Raised when the supplied audio input is invalid."""


class TranscriptionExecutionError(TranscriptionServiceError):
    """Raised when faster-whisper transcription fails."""


@dataclass(frozen=True, slots=True)
class TranscriptionServiceConfiguration:
    """Runtime and quality settings for faster-whisper."""

    model_name: str = "small.en"

    device: str = "cpu"

    compute_type: str = "int8"

    expected_language: str = "en"

    beam_size: int = 5

    best_of: int = 5

    temperature: float = 0.0

    condition_on_previous_text: bool = True

    # Agent 1 already performs VAD.
    vad_filter: bool = False

    word_timestamps: bool = False

    initial_prompt: str | None = None

    # Segment-quality thresholds
    low_log_probability_threshold: float = -1.0

    high_no_speech_probability_threshold: float = 0.60

    high_compression_ratio_threshold: float = 2.40

    minimum_segment_duration_seconds: float = 0.10

    minimum_segment_words: int = 1

    # Overall transcription-quality thresholds
    good_language_probability: float = 0.90

    minimum_language_probability: float = 0.50

    good_coverage_ratio: float = 0.50

    moderate_coverage_ratio: float = 0.20

    maximum_low_confidence_ratio_for_good: float = 0.20

    maximum_low_confidence_ratio_for_moderate: float = 0.50


@dataclass(frozen=True, slots=True)
class TranscriptionServiceResult:
    """Complete result returned by the transcription service."""

    input_audio_path: Path

    model_name: str

    model_device: str

    compute_type: str

    language: LanguageDetection

    segments: list[TranscriptSegment]

    raw_transcript: str

    display_transcript: str

    quality: TranscriptionQuality

    processing_time_seconds: float


class TranscriptionService:
    """Transcribe standardized WAV audio using faster-whisper."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        configuration: TranscriptionServiceConfiguration | None = None,
        model_path: str | Path | None = None,
        model: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.configuration = (
            configuration
            or TranscriptionServiceConfiguration()
        )

        self.model_path = (
            str(model_path)
            if model_path is not None
            else self.configuration.model_name
        )

        # Tests may inject a fake model.
        self._model = model

        self._validate_configuration()

    # =====================================================
    # Model lifecycle
    # =====================================================

    @property
    def model_loaded(self) -> bool:
        """Return whether the model is loaded."""

        return self._model is not None

    def load_model(self) -> Any:
        """Load and cache the configured faster-whisper model."""

        if self._model is not None:
            return self._model

        try:
            self._model = WhisperModel(
                self.model_path,
                device=self.configuration.device,
                compute_type=self.configuration.compute_type,
            )
        except Exception as error:
            raise ASRModelLoadError(
                "Unable to load faster-whisper model "
                f"'{self.model_path}' using "
                f"device='{self.configuration.device}' and "
                f"compute_type='{self.configuration.compute_type}'."
            ) from error

        return self._model

    def unload_model(self) -> None:
        """Release the cached model reference."""

        self._model = None

    # =====================================================
    # Main transcription workflow
    # =====================================================

    def transcribe(
        self,
        audio_path: str | Path,
    ) -> TranscriptionServiceResult:
        """Transcribe one standardized WAV file."""

        started_at = time.perf_counter()

        resolved_audio_path = self._validate_audio_input(
            audio_path
        )

        model = self.load_model()

        try:
            segment_generator, transcription_info = model.transcribe(
                str(resolved_audio_path),
                language=self.configuration.expected_language,
                beam_size=self.configuration.beam_size,
                best_of=self.configuration.best_of,
                temperature=self.configuration.temperature,
                condition_on_previous_text=(
                    self.configuration.condition_on_previous_text
                ),
                vad_filter=self.configuration.vad_filter,
                word_timestamps=self.configuration.word_timestamps,
                initial_prompt=self.configuration.initial_prompt,
            )

            # faster-whisper performs inference lazily.
            raw_segments = list(segment_generator)

        except Exception as error:
            raise TranscriptionExecutionError(
                "faster-whisper failed while transcribing "
                f"'{resolved_audio_path.name}'."
            ) from error

        language = self._create_language_detection(
            transcription_info
        )

        total_audio_duration = self._extract_audio_duration(
            transcription_info,
            raw_segments,
        )

        segments = self._create_transcript_segments(
            raw_segments
        )

        raw_transcript = self._assemble_transcript(
            segments,
            usable_only=False,
        )

        display_transcript = self._assemble_transcript(
            segments,
            usable_only=True,
        )

        quality = self._calculate_transcription_quality(
            segments=segments,
            total_audio_duration_seconds=total_audio_duration,
        )

        return TranscriptionServiceResult(
            input_audio_path=resolved_audio_path,
            model_name=self.configuration.model_name,
            model_device=self.configuration.device,
            compute_type=self.configuration.compute_type,
            language=language,
            segments=segments,
            raw_transcript=raw_transcript,
            display_transcript=display_transcript,
            quality=quality,
            processing_time_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),
        )

    # =====================================================
    # Input validation
    # =====================================================

    def _validate_audio_input(
        self,
        audio_path: str | Path,
    ) -> Path:
        """Validate the standardized WAV supplied by Agent 1."""

        resolved_path = validate_file_exists(
            audio_path
        )

        if resolved_path.suffix.lower() != ".wav":
            raise InvalidTranscriptionInputError(
                "Transcription input must be the standardized "
                "WAV file produced by Agent 1."
            )

        if resolved_path.stat().st_size <= 0:
            raise InvalidTranscriptionInputError(
                "Transcription input is empty."
            )

        return resolved_path

    # =====================================================
    # Language detection
    # =====================================================

    def _create_language_detection(
        self,
        transcription_info: Any,
    ) -> LanguageDetection:
        """Convert faster-whisper language metadata."""

        detected_language = str(
            getattr(
                transcription_info,
                "language",
                "",
            )
            or ""
        ).strip().lower()

        if not detected_language:
            detected_language = "unknown"

        language_probability = self._safe_probability(
            getattr(
                transcription_info,
                "language_probability",
                0.0,
            )
        )

        expected_language = (
            self.configuration
            .expected_language
            .strip()
            .lower()
        )

        return LanguageDetection(
            detected_language=detected_language,
            language_name=self._language_name(
                detected_language
            ),
            language_probability=language_probability,
            expected_language=expected_language,
            is_expected_language=(
                detected_language == expected_language
            ),
        )

    # =====================================================
    # Segment conversion
    # =====================================================

    def _create_transcript_segments(
        self,
        raw_segments: Iterable[Any],
    ) -> list[TranscriptSegment]:
        """Convert faster-whisper segments to Pydantic models."""

        transcript_segments: list[TranscriptSegment] = []

        for fallback_index, raw_segment in enumerate(
            raw_segments
        ):
            text = str(
                getattr(
                    raw_segment,
                    "text",
                    "",
                )
                or ""
            ).strip()

            # Empty segments provide no usable transcript evidence.
            if not text:
                continue

            start_seconds = self._safe_non_negative_float(
                getattr(
                    raw_segment,
                    "start",
                    0.0,
                )
            )

            end_seconds = self._safe_non_negative_float(
                getattr(
                    raw_segment,
                    "end",
                    start_seconds,
                )
            )

            if end_seconds <= start_seconds:
                continue

            duration_seconds = (
                end_seconds - start_seconds
            )

            average_log_probability = self._safe_optional_float(
                getattr(
                    raw_segment,
                    "avg_logprob",
                    None,
                )
            )

            no_speech_probability = (
                self._safe_optional_probability(
                    getattr(
                        raw_segment,
                        "no_speech_prob",
                        None,
                    )
                )
            )

            compression_ratio = (
                self._safe_optional_non_negative_float(
                    getattr(
                        raw_segment,
                        "compression_ratio",
                        None,
                    )
                )
            )

            temperature = self._safe_optional_non_negative_float(
                getattr(
                    raw_segment,
                    "temperature",
                    None,
                )
            )

            word_count = len(
                text.split()
            )

            quality_reasons = self._segment_quality_reasons(
                duration_seconds=duration_seconds,
                word_count=word_count,
                average_log_probability=average_log_probability,
                no_speech_probability=no_speech_probability,
                compression_ratio=compression_ratio,
            )

            low_confidence = bool(
                quality_reasons
            )

            # Low average log probability produces a warning but does not
            # automatically remove the segment. Stronger diagnostic failures
            # make the segment unusable for Agent 3.
            exclusion_reasons = [
                reason
                for reason in quality_reasons
                if reason
                in {
                    "segment_too_short",
                    "segment_has_too_few_words",
                    "high_no_speech_probability",
                    "high_compression_ratio",
                }
            ]

            usable = not exclusion_reasons

            exclusion_reason = (
                "; ".join(exclusion_reasons)
                if exclusion_reasons
                else None
            )

            raw_segment_index = getattr(
                raw_segment,
                "id",
                fallback_index,
            )

            try:
                segment_index = int(
                    raw_segment_index
                )
            except (
                TypeError,
                ValueError,
            ):
                segment_index = fallback_index

            transcript_segments.append(
                TranscriptSegment(
                    segment_id=(
                        f"TRANS-{len(transcript_segments) + 1:04d}"
                    ),
                    segment_index=segment_index,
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
                    text=text,
                    average_log_probability=(
                        average_log_probability
                    ),
                    no_speech_probability=(
                        no_speech_probability
                    ),
                    compression_ratio=compression_ratio,
                    temperature=temperature,
                    word_count=word_count,
                    low_confidence=low_confidence,
                    usable=usable,
                    exclusion_reason=exclusion_reason,
                )
            )

        return transcript_segments

    def _segment_quality_reasons(
        self,
        *,
        duration_seconds: float,
        word_count: int,
        average_log_probability: float | None,
        no_speech_probability: float | None,
        compression_ratio: float | None,
    ) -> list[str]:
        """Identify segment-level quality issues."""

        reasons: list[str] = []

        if (
            duration_seconds
            < self.configuration.minimum_segment_duration_seconds
        ):
            reasons.append(
                "segment_too_short"
            )

        if (
            word_count
            < self.configuration.minimum_segment_words
        ):
            reasons.append(
                "segment_has_too_few_words"
            )

        if (
            average_log_probability is not None
            and average_log_probability
            < self.configuration.low_log_probability_threshold
        ):
            reasons.append(
                "low_average_log_probability"
            )

        if (
            no_speech_probability is not None
            and no_speech_probability
            >= self.configuration.high_no_speech_probability_threshold
        ):
            reasons.append(
                "high_no_speech_probability"
            )

        if (
            compression_ratio is not None
            and compression_ratio
            >= self.configuration.high_compression_ratio_threshold
        ):
            reasons.append(
                "high_compression_ratio"
            )

        return reasons

    # =====================================================
    # Transcript assembly
    # =====================================================

    @staticmethod
    def _assemble_transcript(
        segments: list[TranscriptSegment],
        *,
        usable_only: bool,
    ) -> str:
        """Assemble transcript text without rewriting ASR output."""

        parts = [
            segment.text
            for segment in segments
            if (
                segment.usable
                or not usable_only
            )
        ]

        return " ".join(
            parts
        ).strip()

    # =====================================================
    # Quality calculation
    # =====================================================

    def _calculate_transcription_quality(
        self,
        *,
        segments: list[TranscriptSegment],
        total_audio_duration_seconds: float,
    ) -> TranscriptionQuality:
        """Calculate overall transcription-quality measurements."""

        usable_segments = [
            segment
            for segment in segments
            if segment.usable
        ]

        low_confidence_segments = [
            segment
            for segment in segments
            if segment.low_confidence
        ]

        excluded_segments = [
            segment
            for segment in segments
            if not segment.usable
        ]

        transcribed_duration = self._calculate_covered_duration(
            [
                (
                    segment.start_seconds,
                    segment.end_seconds,
                )
                for segment in segments
            ]
        )

        if total_audio_duration_seconds > 0:
            coverage_ratio = min(
                1.0,
                (
                    transcribed_duration
                    / total_audio_duration_seconds
                ),
            )
        else:
            coverage_ratio = 0.0

        total_word_count = sum(
            segment.word_count
            for segment in usable_segments
        )

        log_probabilities = [
            segment.average_log_probability
            for segment in segments
            if (
                segment.average_log_probability
                is not None
            )
        ]

        no_speech_probabilities = [
            segment.no_speech_probability
            for segment in segments
            if (
                segment.no_speech_probability
                is not None
            )
        ]

        average_log_probability = (
            sum(log_probabilities)
            / len(log_probabilities)
            if log_probabilities
            else None
        )

        average_no_speech_probability = (
            sum(no_speech_probabilities)
            / len(no_speech_probabilities)
            if no_speech_probabilities
            else None
        )

        empty_transcript = (
            total_word_count == 0
            or not usable_segments
        )

        quality_label = self._determine_quality_label(
            segment_count=len(
                segments
            ),
            usable_segment_count=len(
                usable_segments
            ),
            low_confidence_segment_count=len(
                low_confidence_segments
            ),
            total_word_count=total_word_count,
            coverage_ratio=coverage_ratio,
            empty_transcript=empty_transcript,
        )

        quality_score = self._calculate_quality_score(
            segment_count=len(
                segments
            ),
            usable_segment_count=len(
                usable_segments
            ),
            low_confidence_segment_count=len(
                low_confidence_segments
            ),
            coverage_ratio=coverage_ratio,
            total_word_count=total_word_count,
            empty_transcript=empty_transcript,
        )

        return TranscriptionQuality(
            total_audio_duration_seconds=round(
                total_audio_duration_seconds,
                3,
            ),
            transcribed_duration_seconds=round(
                min(
                    transcribed_duration,
                    total_audio_duration_seconds,
                ),
                3,
            ),
            transcript_coverage_ratio=round(
                coverage_ratio,
                4,
            ),
            segment_count=len(
                segments
            ),
            usable_segment_count=len(
                usable_segments
            ),
            low_confidence_segment_count=len(
                low_confidence_segments
            ),
            excluded_segment_count=len(
                excluded_segments
            ),
            total_word_count=total_word_count,
            average_segment_log_probability=(
                round(
                    average_log_probability,
                    6,
                )
                if average_log_probability
                is not None
                else None
            ),
            average_no_speech_probability=(
                round(
                    average_no_speech_probability,
                    6,
                )
                if average_no_speech_probability
                is not None
                else None
            ),
            empty_transcript=empty_transcript,
            quality_label=quality_label,
            quality_score=round(
                quality_score,
                4,
            ),
        )

    def _determine_quality_label(
        self,
        *,
        segment_count: int,
        usable_segment_count: int,
        low_confidence_segment_count: int,
        total_word_count: int,
        coverage_ratio: float,
        empty_transcript: bool,
    ) -> str:
        """Assign good, moderate, or poor transcription quality."""

        if (
            empty_transcript
            or segment_count <= 0
            or usable_segment_count <= 0
            or total_word_count <= 0
        ):
            return "poor"

        low_confidence_ratio = (
            low_confidence_segment_count
            / segment_count
        )

        if (
            coverage_ratio
            >= self.configuration.good_coverage_ratio
            and low_confidence_ratio
            <= self.configuration.maximum_low_confidence_ratio_for_good
        ):
            return "good"

        if (
            coverage_ratio
            >= self.configuration.moderate_coverage_ratio
            and low_confidence_ratio
            <= self.configuration.maximum_low_confidence_ratio_for_moderate
        ):
            return "moderate"

        return "poor"

    def _calculate_quality_score(
        self,
        *,
        segment_count: int,
        usable_segment_count: int,
        low_confidence_segment_count: int,
        coverage_ratio: float,
        total_word_count: int,
        empty_transcript: bool,
    ) -> float:
        """Calculate a transparent heuristic quality score."""

        if (
            empty_transcript
            or segment_count <= 0
            or total_word_count <= 0
        ):
            return 0.0

        usable_ratio = (
            usable_segment_count
            / segment_count
        )

        low_confidence_ratio = (
            low_confidence_segment_count
            / segment_count
        )

        score = (
            0.45
            * coverage_ratio
            + 0.35
            * usable_ratio
            + 0.20
            * (
                1.0
                - low_confidence_ratio
            )
        )

        return max(
            0.0,
            min(
                1.0,
                score,
            ),
        )

    # =====================================================
    # Configuration validation
    # =====================================================

    def _validate_configuration(
        self,
    ) -> None:
        """Validate transcription configuration."""

        if not self.configuration.model_name.strip():
            raise ValueError(
                "model_name cannot be empty."
            )

        if self.configuration.device not in {
            "cpu",
            "cuda",
            "auto",
        }:
            raise ValueError(
                "device must be cpu, cuda, or auto."
            )

        if self.configuration.beam_size <= 0:
            raise ValueError(
                "beam_size must be greater than zero."
            )

        if self.configuration.best_of <= 0:
            raise ValueError(
                "best_of must be greater than zero."
            )

        if (
            self.configuration.minimum_segment_duration_seconds
            <= 0
        ):
            raise ValueError(
                "minimum_segment_duration_seconds must be "
                "greater than zero."
            )

        if (
            self.configuration.minimum_segment_words
            < 1
        ):
            raise ValueError(
                "minimum_segment_words must be at least one."
            )

    # =====================================================
    # Parsing helpers
    # =====================================================

    @staticmethod
    def _extract_audio_duration(
        transcription_info: Any,
        raw_segments: Iterable[Any],
    ) -> float:
        """Read duration from ASR metadata, with segment fallback."""

        duration = getattr(
            transcription_info,
            "duration",
            None,
        )

        try:
            parsed_duration = float(
                duration
            )
        except (
            TypeError,
            ValueError,
        ):
            parsed_duration = 0.0

        if (
            math.isfinite(parsed_duration)
            and parsed_duration > 0
        ):
            return parsed_duration

        segment_end_times = [
            float(
                getattr(
                    segment,
                    "end",
                    0.0,
                )
                or 0.0
            )
            for segment in raw_segments
        ]

        return max(
            segment_end_times,
            default=0.0,
        )

    @staticmethod
    def _calculate_covered_duration(
        intervals: list[
            tuple[float, float]
        ],
    ) -> float:
        """Calculate duration coverage without double-counting overlaps."""

        valid_intervals = sorted(
            (
                max(
                    0.0,
                    float(start),
                ),
                max(
                    0.0,
                    float(end),
                ),
            )
            for start, end in intervals
            if end > start
        )

        if not valid_intervals:
            return 0.0

        merged: list[
            tuple[float, float]
        ] = []

        current_start, current_end = (
            valid_intervals[0]
        )

        for next_start, next_end in (
            valid_intervals[1:]
        ):
            if next_start <= current_end:
                current_end = max(
                    current_end,
                    next_end,
                )
            else:
                merged.append(
                    (
                        current_start,
                        current_end,
                    )
                )

                current_start = next_start
                current_end = next_end

        merged.append(
            (
                current_start,
                current_end,
            )
        )

        return sum(
            end - start
            for start, end in merged
        )

    @staticmethod
    def _language_name(
        language_code: str,
    ) -> str | None:
        """Return readable names for common language codes."""

        names = {
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "hi": "Hindi",
            "it": "Italian",
            "ja": "Japanese",
            "ko": "Korean",
            "pt": "Portuguese",
            "ru": "Russian",
            "zh": "Chinese",
        }

        return names.get(
            language_code
        )

    @staticmethod
    def _safe_probability(
        value: Any,
    ) -> float:
        """Parse and clamp a required probability."""

        try:
            number = float(
                value
            )
        except (
            TypeError,
            ValueError,
        ):
            number = 0.0

        if not math.isfinite(
            number
        ):
            number = 0.0

        return max(
            0.0,
            min(
                1.0,
                number,
            ),
        )

    @classmethod
    def _safe_optional_probability(
        cls,
        value: Any,
    ) -> float | None:
        """Parse and clamp an optional probability."""

        if value is None:
            return None

        return cls._safe_probability(
            value
        )

    @staticmethod
    def _safe_non_negative_float(
        value: Any,
    ) -> float:
        """Parse and clamp a finite number to zero or above."""

        try:
            number = float(
                value
            )
        except (
            TypeError,
            ValueError,
        ):
            return 0.0

        if not math.isfinite(
            number
        ):
            return 0.0

        return max(
            0.0,
            number,
        )

    @staticmethod
    def _safe_optional_float(
        value: Any,
    ) -> float | None:
        """Parse an optional finite float."""

        if value is None:
            return None

        try:
            number = float(
                value
            )
        except (
            TypeError,
            ValueError,
        ):
            return None

        if not math.isfinite(
            number
        ):
            return None

        return number

    @classmethod
    def _safe_optional_non_negative_float(
        cls,
        value: Any,
    ) -> float | None:
        """Parse an optional non-negative finite float."""

        parsed = cls._safe_optional_float(
            value
        )

        if parsed is None:
            return None

        return max(
            0.0,
            parsed,
        )