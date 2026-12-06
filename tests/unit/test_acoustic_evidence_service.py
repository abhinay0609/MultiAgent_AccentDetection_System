"""Unit tests for deterministic acoustic evidence extraction."""

from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import soundfile as sf

from src.config.constants import InputSourceType
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
)
from src.schemas.media import (
    AudioQuality,
    MediaMetadata,
    MediaProcessingResult,
)
from src.schemas.transcription import (
    LanguageDetection,
    TranscriptionQuality,
    TranscriptionResult,
    TranscriptSegment,
)
from src.services.acoustic_evidence_service import (
    AcousticEvidenceService,
    AcousticEvidenceServiceError,
)

SAMPLE_RATE = 16_000


def create_tone(
    duration_seconds: float,
    *,
    frequency_hz: float = 180.0,
    amplitude: float = 0.30,
) -> np.ndarray:
    """Create a mono sine-wave fixture."""

    sample_count = int(
        duration_seconds * SAMPLE_RATE
    )

    timestamps = (
        np.arange(
            sample_count,
            dtype=np.float32,
        )
        / SAMPLE_RATE
    )

    return (
        amplitude
        * np.sin(
            2
            * np.pi
            * frequency_hz
            * timestamps
        )
    ).astype(np.float32)


def create_test_audio(
    tmp_path: Path,
) -> Path:
    """Create an audio fixture with speech-like tones and pauses."""

    waveform = np.concatenate(
        [
            np.zeros(
                int(0.5 * SAMPLE_RATE),
                dtype=np.float32,
            ),
            create_tone(2.0),
            np.zeros(
                int(0.5 * SAMPLE_RATE),
                dtype=np.float32,
            ),
            create_tone(
                2.0,
                frequency_hz=220.0,
            ),
            np.zeros(
                int(0.5 * SAMPLE_RATE),
                dtype=np.float32,
            ),
        ]
    )

    audio_path = tmp_path / "standardized.wav"

    sf.write(
        audio_path,
        waveform,
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    return audio_path


def create_media_result(
    audio_path: Path,
) -> MediaProcessingResult:
    duration_seconds = 5.5

    metadata = MediaMetadata(
        source_type=InputSourceType.LOCAL_FILE,
        source_name=audio_path.name,
        local_media_path=audio_path,
        original_filename=audio_path.name,
        file_extension=".wav",
        file_size_bytes=audio_path.stat().st_size,
        container_format="wav",
        duration_seconds=duration_seconds,
        audio_stream_present=True,
        video_stream_present=False,
        audio_codec="pcm_s16le",
        original_sample_rate_hz=SAMPLE_RATE,
        original_channels=1,
    )

    quality = AudioQuality(
        speech_detected=True,
        total_duration_seconds=duration_seconds,
        usable_speech_seconds=4.0,
        speech_ratio=round(
            4.0 / duration_seconds,
            4,
        ),
        silence_duration_seconds=1.5,
        silence_ratio=round(
            1.5 / duration_seconds,
            4,
        ),
        average_rms_energy=0.15,
        peak_amplitude=0.30,
        clipping_detected=False,
        excessive_silence_detected=False,
        quality_label="good",
        quality_score=0.90,
    )

    return MediaProcessingResult(
        job_id=uuid4(),
        status=AgentStatus.SUCCESS,
        metadata=metadata,
        standardized_audio_path=audio_path,
        standardized_format="wav",
        standardized_codec="pcm_s16le",
        standardized_sample_rate_hz=SAMPLE_RATE,
        standardized_channels=1,
        standardized_sample_width_bits=16,
        audio_quality=quality,
        next_agent=AgentName.TRANSCRIPTION,
        can_continue=True,
    )


def create_transcription_result(
    job_id,
    audio_path: Path,
) -> TranscriptionResult:
    segment_one_text = "This is the first speech segment."
    segment_two_text = "This is another clear speech segment."

    segments = [
        TranscriptSegment(
            segment_id="TRANS-0001",
            segment_index=0,
            start_seconds=0.5,
            end_seconds=2.5,
            duration_seconds=2.0,
            text=segment_one_text,
            average_log_probability=-0.20,
            no_speech_probability=0.01,
            compression_ratio=1.10,
            temperature=0.0,
            word_count=len(
                segment_one_text.split()
            ),
            low_confidence=False,
            usable=True,
        ),
        TranscriptSegment(
            segment_id="TRANS-0002",
            segment_index=1,
            start_seconds=3.0,
            end_seconds=5.0,
            duration_seconds=2.0,
            text=segment_two_text,
            average_log_probability=-0.25,
            no_speech_probability=0.02,
            compression_ratio=1.15,
            temperature=0.0,
            word_count=len(
                segment_two_text.split()
            ),
            low_confidence=False,
            usable=True,
        ),
    ]

    total_words = sum(
        segment.word_count
        for segment in segments
    )

    return TranscriptionResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        model_name="small.en",
        model_device="cpu",
        compute_type="int8",
        input_audio_path=audio_path,
        language=LanguageDetection(
            detected_language="en",
            language_name="English",
            language_probability=0.99,
            expected_language="en",
            is_expected_language=True,
        ),
        segments=segments,
        raw_transcript=" ".join(
            segment.text
            for segment in segments
        ),
        display_transcript=" ".join(
            segment.text
            for segment in segments
        ),
        transcription_quality=TranscriptionQuality(
            total_audio_duration_seconds=5.5,
            transcribed_duration_seconds=4.0,
            transcript_coverage_ratio=round(
                4.0 / 5.5,
                4,
            ),
            segment_count=2,
            usable_segment_count=2,
            low_confidence_segment_count=0,
            excluded_segment_count=0,
            total_word_count=total_words,
            average_segment_log_probability=-0.225,
            average_no_speech_probability=0.015,
            empty_transcript=False,
            quality_label="good",
            quality_score=0.90,
        ),
        next_agent=AgentName.SPEECH_EVIDENCE,
        can_continue=True,
    )


def test_extracts_acoustic_measurements(
    tmp_path: Path,
) -> None:
    audio_path = create_test_audio(
        tmp_path
    )

    media_result = create_media_result(
        audio_path
    )

    transcription_result = (
        create_transcription_result(
            media_result.job_id,
            audio_path,
        )
    )

    result = AcousticEvidenceService().analyze(
        media_result,
        transcription_result,
    )

    assert result.audio_path == audio_path.resolve()
    assert result.clean_chunk_count == 2
    assert result.total_word_count > 0

    assert (
        result.usable_speech_duration_seconds
        == pytest.approx(
            4.0,
            abs=0.05,
        )
    )

    assert (
        result.pause_duration_seconds
        == pytest.approx(
            1.5,
            abs=0.10,
        )
    )

    assert (
        result.pause_ratio
        == pytest.approx(
            1.5 / 5.5,
            abs=0.02,
        )
    )

    assert (
        result.speaking_rate_words_per_minute
        > 0
    )


def test_extracts_energy_statistics(
    tmp_path: Path,
) -> None:
    audio_path = create_test_audio(
        tmp_path
    )

    media_result = create_media_result(
        audio_path
    )

    transcription_result = (
        create_transcription_result(
            media_result.job_id,
            audio_path,
        )
    )

    result = AcousticEvidenceService().analyze(
        media_result,
        transcription_result,
    )

    assert result.energy.mean_rms > 0
    assert result.energy.median_rms >= 0
    assert result.energy.maximum_rms > 0
    assert (
        result.energy.standard_deviation_rms
        >= 0
    )


def test_extracts_pitch_statistics(
    tmp_path: Path,
) -> None:
    audio_path = create_test_audio(
        tmp_path
    )

    media_result = create_media_result(
        audio_path
    )

    transcription_result = (
        create_transcription_result(
            media_result.job_id,
            audio_path,
        )
    )

    result = AcousticEvidenceService().analyze(
        media_result,
        transcription_result,
    )

    assert result.pitch.mean_hz is not None
    assert result.pitch.median_hz is not None
    assert result.pitch.minimum_hz is not None
    assert result.pitch.maximum_hz is not None
    assert 0 <= result.pitch.voiced_frame_ratio <= 1


def test_fails_without_standardized_audio(
    tmp_path: Path,
) -> None:
    missing_path = (
        tmp_path
        / "missing.wav"
    )

    media_result = create_media_result(
        create_test_audio(
            tmp_path
        )
    )

    transcription_result = (
        create_transcription_result(
            media_result.job_id,
            media_result.standardized_audio_path,
        )
    )

    media_result.standardized_audio_path = (
        missing_path
    )

    with pytest.raises(
        FileNotFoundError
    ):
        AcousticEvidenceService().analyze(
            media_result,
            transcription_result,
        )


def test_fails_without_transcription_quality(
    tmp_path: Path,
) -> None:
    audio_path = create_test_audio(
        tmp_path
    )

    media_result = create_media_result(
        audio_path
    )

    transcription_result = (
        create_transcription_result(
            media_result.job_id,
            audio_path,
        )
    )

    transcription_data = (
        transcription_result.model_dump()
    )
    transcription_data.update(
        status=AgentStatus.FAILED,
        transcription_quality=None,
        errors=[
            ErrorDetail(
                code="TRANSCRIPTION_FAILED",
                message="Transcription failed.",
                agent=AgentName.TRANSCRIPTION,
            )
        ],
        next_agent=None,
        can_continue=False,
    )
    transcription_result = (
        TranscriptionResult.model_validate(
            transcription_data
        )
    )

    with pytest.raises(
        AcousticEvidenceServiceError
    ):
        AcousticEvidenceService().analyze(
            media_result,
            transcription_result,
        )