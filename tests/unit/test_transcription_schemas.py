"""Unit tests for Agent 2 transcription schemas."""

from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    WarningDetail,
)
from src.schemas.transcription import (
    LanguageDetection,
    TranscriptionQuality,
    TranscriptionResult,
    TranscriptSegment,
)


def create_english_language() -> LanguageDetection:
    return LanguageDetection(
        detected_language="en",
        language_name="English",
        language_probability=1.0,
        expected_language="en",
        is_expected_language=True,
    )


def create_transcript_segment() -> TranscriptSegment:
    text = "The stale smell of old beer lingers."

    return TranscriptSegment(
        segment_id="TRANS-0001",
        segment_index=0,
        start_seconds=0.0,
        end_seconds=4.0,
        duration_seconds=4.0,
        text=text,
        average_log_probability=-0.20,
        no_speech_probability=0.01,
        compression_ratio=1.25,
        temperature=0.0,
        word_count=len(text.split()),
        low_confidence=False,
        usable=True,
    )


def create_transcription_quality() -> TranscriptionQuality:
    return TranscriptionQuality(
        total_audio_duration_seconds=4.0,
        transcribed_duration_seconds=4.0,
        transcript_coverage_ratio=1.0,
        segment_count=1,
        usable_segment_count=1,
        low_confidence_segment_count=0,
        excluded_segment_count=0,
        total_word_count=7,
        average_segment_log_probability=-0.20,
        average_no_speech_probability=0.01,
        empty_transcript=False,
        quality_label="good",
        quality_score=0.95,
    )


def test_valid_language_detection() -> None:
    language = create_english_language()

    assert language.detected_language == "en"
    assert language.is_expected_language is True


def test_language_match_must_be_consistent() -> None:
    with pytest.raises(ValidationError):
        LanguageDetection(
            detected_language="es",
            language_name="Spanish",
            language_probability=0.95,
            expected_language="en",
            is_expected_language=True,
        )


def test_valid_transcript_segment() -> None:
    segment = create_transcript_segment()

    assert segment.segment_id == "TRANS-0001"
    assert segment.word_count == 7
    assert segment.usable is True


def test_segment_duration_must_match_timestamps() -> None:
    with pytest.raises(ValidationError):
        TranscriptSegment(
            segment_id="TRANS-0001",
            segment_index=0,
            start_seconds=0.0,
            end_seconds=4.0,
            duration_seconds=2.0,
            text="Test transcript.",
            word_count=2,
        )


def test_segment_word_count_must_match_text() -> None:
    with pytest.raises(ValidationError):
        TranscriptSegment(
            segment_id="TRANS-0001",
            segment_index=0,
            start_seconds=0.0,
            end_seconds=2.0,
            duration_seconds=2.0,
            text="Test transcript.",
            word_count=10,
        )


def test_unusable_segment_requires_reason() -> None:
    with pytest.raises(ValidationError):
        TranscriptSegment(
            segment_id="TRANS-0002",
            segment_index=1,
            start_seconds=4.0,
            end_seconds=5.0,
            duration_seconds=1.0,
            text="Unclear.",
            word_count=1,
            usable=False,
        )


def test_valid_transcription_quality() -> None:
    quality = create_transcription_quality()

    assert quality.empty_transcript is False
    assert quality.total_word_count == 7
    assert quality.quality_label == "good"


def test_invalid_coverage_ratio_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TranscriptionQuality(
            total_audio_duration_seconds=10.0,
            transcribed_duration_seconds=5.0,
            transcript_coverage_ratio=0.90,
            segment_count=1,
            usable_segment_count=1,
            total_word_count=2,
            empty_transcript=False,
        )


def test_empty_transcript_cannot_have_words() -> None:
    with pytest.raises(ValidationError):
        TranscriptionQuality(
            total_audio_duration_seconds=10.0,
            transcribed_duration_seconds=0.0,
            transcript_coverage_ratio=0.0,
            segment_count=0,
            usable_segment_count=0,
            total_word_count=5,
            empty_transcript=True,
        )


def test_successful_transcription_result() -> None:
    segment = create_transcript_segment()
    transcript = segment.text

    result = TranscriptionResult(
        job_id=uuid4(),
        status=AgentStatus.SUCCESS,
        model_name="small.en",
        model_device="cpu",
        compute_type="int8",
        input_audio_path=Path(
            "data/jobs/job/working/standardized_audio.wav"
        ),
        language=create_english_language(),
        segments=[segment],
        raw_transcript=transcript,
        display_transcript=transcript,
        transcription_quality=create_transcription_quality(),
        warnings=[],
        errors=[],
        next_agent=AgentName.SPEECH_EVIDENCE,
        can_continue=True,
        processing_time_seconds=1.5,
    )

    assert result.can_continue is True
    assert result.next_agent == AgentName.SPEECH_EVIDENCE
    assert len(result.segments) == 1


def test_success_requires_transcript_segments() -> None:
    with pytest.raises(ValidationError):
        TranscriptionResult(
            job_id=uuid4(),
            status=AgentStatus.SUCCESS,
            model_name="small.en",
            model_device="cpu",
            compute_type="int8",
            input_audio_path=Path("standardized.wav"),
            language=create_english_language(),
            segments=[],
            raw_transcript="Some transcript.",
            display_transcript="Some transcript.",
            transcription_quality=create_transcription_quality(),
            next_agent=AgentName.SPEECH_EVIDENCE,
            can_continue=True,
        )


def test_success_with_warnings_requires_warning() -> None:
    segment = create_transcript_segment()

    with pytest.raises(ValidationError):
        TranscriptionResult(
            job_id=uuid4(),
            status=AgentStatus.SUCCESS_WITH_WARNINGS,
            model_name="small.en",
            model_device="cpu",
            compute_type="int8",
            input_audio_path=Path("standardized.wav"),
            language=create_english_language(),
            segments=[segment],
            raw_transcript=segment.text,
            display_transcript=segment.text,
            transcription_quality=create_transcription_quality(),
            next_agent=AgentName.SPEECH_EVIDENCE,
            can_continue=True,
        )


def test_valid_success_with_warning() -> None:
    segment = create_transcript_segment()

    result = TranscriptionResult(
        job_id=uuid4(),
        status=AgentStatus.SUCCESS_WITH_WARNINGS,
        model_name="small.en",
        model_device="cpu",
        compute_type="int8",
        input_audio_path=Path("standardized.wav"),
        language=create_english_language(),
        segments=[segment],
        raw_transcript=segment.text,
        display_transcript=segment.text,
        transcription_quality=create_transcription_quality(),
        warnings=[
            WarningDetail(
                code="LOW_TRANSCRIPT_COVERAGE",
                message="Some speech could not be transcribed.",
                agent=AgentName.TRANSCRIPTION,
            )
        ],
        next_agent=AgentName.SPEECH_EVIDENCE,
        can_continue=True,
    )

    assert len(result.warnings) == 1


def test_failed_result_requires_error() -> None:
    with pytest.raises(ValidationError):
        TranscriptionResult(
            job_id=uuid4(),
            status=AgentStatus.FAILED,
            can_continue=False,
        )


def test_valid_failed_result() -> None:
    result = TranscriptionResult(
        job_id=uuid4(),
        status=AgentStatus.FAILED,
        errors=[
            ErrorDetail(
                code="ASR_MODEL_FAILURE",
                message="The ASR model failed.",
                agent=AgentName.TRANSCRIPTION,
            )
        ],
        next_agent=None,
        can_continue=False,
    )

    assert result.status == AgentStatus.FAILED
    assert len(result.errors) == 1