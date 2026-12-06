"""Unit tests for Agent 3: Speech Evidence Agent."""

from pathlib import Path
from uuid import uuid4

from src.agents.speech_evidence_agent import (
    SpeechEvidenceAgent,
)
from src.config.constants import InputSourceType
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.evidence import (
    AcousticEvidence,
    EnergyStatistics,
    LinguisticEvidence,
    LinguisticObservation,
    PitchStatistics,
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
    AcousticEvidenceServiceError,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceServiceError,
)


class FakeAcousticService:
    def __init__(
        self,
        *,
        result=None,
        error=None,
    ) -> None:
        self.result = result
        self.error = error

    def analyze(
        self,
        media_result,
        transcription_result,
    ):
        if self.error is not None:
            raise self.error

        return self.result


class FakeLinguisticService:
    def __init__(
        self,
        *,
        result=None,
        error=None,
    ) -> None:
        self.result = result
        self.error = error

    def analyze(
        self,
        transcription_result,
    ):
        if self.error is not None:
            raise self.error

        return self.result


def create_audio_file(
    tmp_path: Path,
) -> Path:
    audio_path = (
        tmp_path
        / "standardized.wav"
    )

    audio_path.write_bytes(
        b"test audio"
    )

    return audio_path


def create_media_result(
    audio_path: Path,
    *,
    can_continue: bool = True,
) -> MediaProcessingResult:
    if not can_continue:
        return MediaProcessingResult(
            job_id=uuid4(),
            status=(
                AgentStatus
                .INSUFFICIENT_EVIDENCE
            ),
            standardized_audio_path=audio_path,
            can_continue=False,
            next_agent=None,
        )

    metadata = MediaMetadata(
        source_type=InputSourceType.LOCAL_FILE,
        source_name=audio_path.name,
        local_media_path=audio_path,
        original_filename=audio_path.name,
        file_extension=".wav",
        file_size_bytes=audio_path.stat().st_size,
        container_format="wav",
        duration_seconds=12.0,
        audio_stream_present=True,
        video_stream_present=False,
        audio_codec="pcm_s16le",
        original_sample_rate_hz=16_000,
        original_channels=1,
    )

    quality = AudioQuality(
        speech_detected=True,
        total_duration_seconds=12.0,
        usable_speech_seconds=10.0,
        speech_ratio=round(
            10.0 / 12.0,
            4,
        ),
        silence_duration_seconds=2.0,
        silence_ratio=round(
            2.0 / 12.0,
            4,
        ),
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
        standardized_sample_rate_hz=16_000,
        standardized_channels=1,
        standardized_sample_width_bits=16,
        audio_quality=quality,
        next_agent=AgentName.TRANSCRIPTION,
        can_continue=True,
    )


def create_transcription_result(
    job_id,
    audio_path: Path,
    *,
    can_continue: bool = True,
) -> TranscriptionResult:
    if not can_continue:
        return TranscriptionResult(
            job_id=job_id,
            status=(
                AgentStatus
                .INSUFFICIENT_EVIDENCE
            ),
            input_audio_path=audio_path,
            can_continue=False,
            next_agent=None,
        )

    text = (
        "This is a clear English transcript "
        "with enough words for analysis."
    )

    segment = TranscriptSegment(
        segment_id="TRANS-0001",
        segment_index=0,
        start_seconds=0.5,
        end_seconds=10.5,
        duration_seconds=10.0,
        text=text,
        average_log_probability=-0.20,
        no_speech_probability=0.01,
        compression_ratio=1.10,
        temperature=0.0,
        word_count=len(
            text.split()
        ),
        low_confidence=False,
        usable=True,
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
        segments=[segment],
        raw_transcript=text,
        display_transcript=text,
        transcription_quality=TranscriptionQuality(
            total_audio_duration_seconds=12.0,
            transcribed_duration_seconds=10.0,
            transcript_coverage_ratio=round(
                10.0 / 12.0,
                4,
            ),
            segment_count=1,
            usable_segment_count=1,
            low_confidence_segment_count=0,
            excluded_segment_count=0,
            total_word_count=len(
                text.split()
            ),
            average_segment_log_probability=-0.20,
            average_no_speech_probability=0.01,
            empty_transcript=False,
            quality_label="good",
            quality_score=0.90,
        ),
        next_agent=AgentName.SPEECH_EVIDENCE,
        can_continue=True,
    )


def create_acoustic_evidence(
    audio_path: Path,
    *,
    usable_seconds: float = 10.0,
    chunk_count: int = 1,
    word_count: int = 11,
) -> AcousticEvidence:
    return AcousticEvidence(
        audio_path=audio_path,
        total_audio_duration_seconds=12.0,
        usable_speech_duration_seconds=(
            usable_seconds
        ),
        clean_chunk_count=chunk_count,
        total_word_count=word_count,
        speaking_rate_words_per_minute=66.0,
        pause_duration_seconds=2.0,
        pause_ratio=round(
            2.0 / 12.0,
            4,
        ),
        pitch=PitchStatistics(
            mean_hz=180.0,
            median_hz=175.0,
            minimum_hz=110.0,
            maximum_hz=260.0,
            standard_deviation_hz=25.0,
            voiced_frame_ratio=0.80,
        ),
        energy=EnergyStatistics(
            mean_rms=0.10,
            median_rms=0.09,
            maximum_rms=0.30,
            standard_deviation_rms=0.04,
        ),
    )


def create_linguistic_evidence() -> LinguisticEvidence:
    return LinguisticEvidence(
        analysis_available=True,
        provider="Google Gemini",
        model_name="gemini-2.5-flash",
        observations=[
            LinguisticObservation(
                category="discourse_marker",
                observation=(
                    "The segment contains an ordinary "
                    "conversational connector."
                ),
                quoted_text="for analysis",
                source_segment_ids=[
                    "TRANS-0001"
                ],
                reliability="moderate",
                limitation=(
                    "The wording does not establish an accent."
                ),
            )
        ],
        summary=(
            "The transcript contains ordinary "
            "conversational wording."
        ),
        limitations=[
            (
                "Transcript text cannot provide "
                "acoustic pronunciation evidence."
            )
        ],
    )


def test_success_routes_to_agent4(
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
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

    agent = SpeechEvidenceAgent(
        acoustic_service=FakeAcousticService(
            result=create_acoustic_evidence(
                audio_path
            )
        ),
        linguistic_service=FakeLinguisticService(
            result=create_linguistic_evidence()
        ),
    )

    result = agent.process(
        media_result,
        transcription_result,
    )

    assert result.status == AgentStatus.SUCCESS
    assert result.can_continue

    assert (
        result.next_agent
        == AgentName.ACCENT_CLASSIFICATION
    )

    assert result.acoustic_evidence is not None
    assert result.linguistic_evidence is not None
    assert result.evidence_quality is not None
    assert result.evidence_items

    evidence_ids = {
        item.evidence_id
        for item in result.evidence_items
    }

    assert "TEMP-0001" in evidence_ids
    assert "TEMP-0002" in evidence_ids
    assert "PROS-0001" in evidence_ids
    assert "ACOU-0001" in evidence_ids
    assert "LING-0001" in evidence_ids


def test_gemini_failure_uses_deterministic_fallback(
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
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

    agent = SpeechEvidenceAgent(
        acoustic_service=FakeAcousticService(
            result=create_acoustic_evidence(
                audio_path
            )
        ),
        linguistic_service=FakeLinguisticService(
            error=LinguisticEvidenceServiceError(
                "Gemini unavailable."
            )
        ),
    )

    result = agent.process(
        media_result,
        transcription_result,
    )

    assert (
        result.status
        == AgentStatus.SUCCESS_WITH_WARNINGS
    )

    assert result.can_continue
    assert result.linguistic_evidence is None

    assert any(
        warning.code
        == "LINGUISTIC_LLM_UNAVAILABLE"
        for warning in result.warnings
    )


def test_insufficient_evidence_stops(
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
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

    weak_acoustic_evidence = (
        create_acoustic_evidence(
            audio_path,
            usable_seconds=2.0,
            chunk_count=0,
            word_count=2,
        )
    )

    agent = SpeechEvidenceAgent(
        acoustic_service=FakeAcousticService(
            result=weak_acoustic_evidence
        ),
        linguistic_service=FakeLinguisticService(
            result=create_linguistic_evidence()
        ),
        minimum_usable_seconds=5.0,
        minimum_clean_chunks=1,
        minimum_words=3,
    )

    result = agent.process(
        media_result,
        transcription_result,
    )

    assert (
        result.status
        == AgentStatus.INSUFFICIENT_EVIDENCE
    )

    assert not result.can_continue
    assert result.next_agent is None

    assert any(
        warning.code
        == "INSUFFICIENT_EVIDENCE_QUALITY"
        for warning in result.warnings
    )


def test_upstream_stop_is_respected(
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
        tmp_path
    )

    media_result = create_media_result(
        audio_path,
        can_continue=False,
    )

    transcription_result = (
        create_transcription_result(
            media_result.job_id,
            audio_path,
            can_continue=False,
        )
    )

    agent = SpeechEvidenceAgent(
        acoustic_service=FakeAcousticService(
            result=None
        ),
        linguistic_service=FakeLinguisticService(
            result=None
        ),
    )

    result = agent.process(
        media_result,
        transcription_result,
    )

    assert (
        result.status
        == AgentStatus.INSUFFICIENT_EVIDENCE
    )

    assert not result.can_continue

    assert any(
        warning.code
        == "UPSTREAM_AGENT_STOPPED"
        for warning in result.warnings
    )


def test_acoustic_failure_returns_failed_result(
    tmp_path: Path,
) -> None:
    audio_path = create_audio_file(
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

    agent = SpeechEvidenceAgent(
        acoustic_service=FakeAcousticService(
            error=AcousticEvidenceServiceError(
                "Audio could not be analyzed."
            )
        ),
        linguistic_service=FakeLinguisticService(
            result=None
        ),
    )

    result = agent.process(
        media_result,
        transcription_result,
    )

    assert result.status == AgentStatus.FAILED
    assert not result.can_continue

    assert (
        result.errors[0].code
        == "ACOUSTIC_EVIDENCE_FAILURE"
    )