"""Unit tests for Agent 5: deterministic validation."""

from pathlib import Path
from uuid import uuid4

from src.agents.validation_agent import ValidationAgent
from src.config.constants import InputSourceType
from src.config.settings import Settings
from src.schemas.classification import (
    AccentCandidate,
    AccentChunkPrediction,
    AccentClassificationResult,
    ClassificationDecision,
)
from src.schemas.common import AgentName, AgentStatus, WarningDetail
from src.schemas.evidence import (
    AcousticEvidence,
    EnergyStatistics,
    EvidenceItem,
    EvidenceQuality,
    EvidenceReliability,
    EvidenceType,
    PitchStatistics,
    SpeechEvidenceResult,
)
from src.schemas.media import (
    AudioQuality,
    MediaMetadata,
    MediaProcessingResult,
    SpeechSegment,
)
from src.schemas.transcription import (
    LanguageDetection,
    TranscriptionQuality,
    TranscriptionResult,
    TranscriptSegment,
)
from src.schemas.validation import (
    LLMReviewStatus,
    ValidationDecision,
    ValidationRule,
)
from src.services.llm_service import LLMReviewResponse


def create_inputs(
    tmp_path: Path,
    *,
    media_quality_label: str = "good",
    media_quality_score: float = 0.9,
    evidence_quality_label: str = "good",
    evidence_quality_score: float = 0.9,
    usable_speech_seconds: float = 8.0,
    clean_chunk_count: int = 1,
    word_count: int = 20,
    classifier_decision: ClassificationDecision = (
        ClassificationDecision.CLASSIFIED
    ),
    predicted_accent: str | None = "us",
    top_score_margin: float = 0.4,
    chunk_labels: tuple[str, ...] = ("us",),
    upstream_warning: bool = False,
) -> tuple[
    MediaProcessingResult,
    TranscriptionResult,
    SpeechEvidenceResult,
    AccentClassificationResult,
]:
    job_id = uuid4()
    audio_path = tmp_path / "standardized.wav"
    audio_path.write_bytes(b"test audio")
    media_warnings = (
        [
            WarningDetail(
                code="TEST_MEDIA_WARNING",
                message="Media quality has a known limitation.",
                agent=AgentName.MEDIA_PROCESSING,
            )
        ]
        if upstream_warning
        else []
    )
    media_result = MediaProcessingResult(
        job_id=job_id,
        status=(
            AgentStatus.SUCCESS_WITH_WARNINGS
            if media_warnings
            else AgentStatus.SUCCESS
        ),
        metadata=MediaMetadata(
            source_type=InputSourceType.LOCAL_FILE,
            source_name=audio_path.name,
            local_media_path=audio_path,
            original_filename=audio_path.name,
            file_extension=".wav",
            file_size_bytes=audio_path.stat().st_size,
            duration_seconds=10.0,
            audio_stream_present=True,
        ),
        standardized_audio_path=audio_path,
        standardized_format="wav",
        standardized_codec="pcm_s16le",
        standardized_sample_rate_hz=16_000,
        standardized_channels=1,
        standardized_sample_width_bits=16,
        speech_segments=[
            SpeechSegment(
                segment_id="MEDIA-0001",
                start_seconds=1.0,
                end_seconds=6.0,
                duration_seconds=5.0,
            )
        ],
        audio_quality=AudioQuality(
            speech_detected=True,
            total_duration_seconds=10.0,
            usable_speech_seconds=8.0,
            speech_ratio=0.8,
            silence_duration_seconds=2.0,
            silence_ratio=0.2,
            quality_label=media_quality_label,
            quality_score=media_quality_score,
        ),
        warnings=media_warnings,
        next_agent=AgentName.TRANSCRIPTION,
        can_continue=True,
    )
    transcription_result = TranscriptionResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        input_audio_path=audio_path,
        language=LanguageDetection(
            detected_language="en",
            language_name="English",
            language_probability=0.99,
            expected_language="en",
            is_expected_language=True,
        ),
        segments=[
            TranscriptSegment(
                segment_id="TRANS-0001",
                segment_index=0,
                start_seconds=1.0,
                end_seconds=9.0,
                duration_seconds=8.0,
                text="one two three four five six seven eight",
                word_count=8,
            )
        ],
        raw_transcript="one two three four five six seven eight",
        display_transcript="One, two, three, four, five, six, seven, eight.",
        transcription_quality=TranscriptionQuality(
            total_audio_duration_seconds=10.0,
            transcribed_duration_seconds=8.0,
            transcript_coverage_ratio=0.8,
            segment_count=1,
            usable_segment_count=1,
            total_word_count=8,
            quality_label="good",
        ),
        next_agent=AgentName.SPEECH_EVIDENCE,
        can_continue=True,
    )
    evidence_result = SpeechEvidenceResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        acoustic_evidence=AcousticEvidence(
            audio_path=audio_path,
            total_audio_duration_seconds=10.0,
            usable_speech_duration_seconds=usable_speech_seconds,
            clean_chunk_count=clean_chunk_count,
            total_word_count=word_count,
            speaking_rate_words_per_minute=150.0,
            pause_duration_seconds=2.0,
            pause_ratio=0.2,
            pitch=PitchStatistics(),
            energy=EnergyStatistics(
                mean_rms=0.1,
                median_rms=0.1,
                maximum_rms=0.2,
                standard_deviation_rms=0.05,
            ),
        ),
        evidence_quality=EvidenceQuality(
            quality_label=evidence_quality_label,
            quality_score=evidence_quality_score,
            sufficient_audio=usable_speech_seconds >= 5,
            sufficient_transcript=word_count >= 3,
            clean_chunk_count=clean_chunk_count,
        ),
        evidence_items=[
            EvidenceItem(
                evidence_id="ACOU-0001",
                evidence_type=EvidenceType.ACOUSTIC,
                observation="Measured mean RMS energy.",
                reliability=EvidenceReliability.HIGH,
                numeric_value=0.1,
                unit="normalized_rms",
            )
        ],
        next_agent=AgentName.ACCENT_CLASSIFICATION,
        can_continue=True,
    )
    classification_warnings = (
        [
            WarningDetail(
                code="AMBIGUOUS_CLASSIFICATION",
                message="Top scores are close.",
                agent=AgentName.ACCENT_CLASSIFICATION,
            )
        ]
        if classifier_decision == ClassificationDecision.AMBIGUOUS
        else []
    )
    classification_result = AccentClassificationResult(
        job_id=job_id,
        status=(
            AgentStatus.SUCCESS_WITH_WARNINGS
            if classification_warnings
            else AgentStatus.SUCCESS
        ),
        decision=classifier_decision,
        predicted_accent=predicted_accent,
        supported_taxonomy=["us", "canada", "england"],
        ranked_candidates=[
            AccentCandidate(
                rank=1,
                label="us",
                model_score=0.8,
                is_supported=True,
            ),
            AccentCandidate(
                rank=2,
                label="canada",
                model_score=0.4,
                is_supported=True,
            ),
        ],
        chunk_predictions=[
            AccentChunkPrediction(
                chunk_index=index,
                start_seconds=float(index - 1),
                end_seconds=float(index),
                label=label,
                model_score=0.8,
                is_supported=label in {"us", "canada", "england"},
            )
            for index, label in enumerate(chunk_labels, start=1)
        ],
        top_score_margin=top_score_margin,
        warnings=classification_warnings,
        next_agent=AgentName.VALIDATION,
        can_continue=True,
    )
    return (
        media_result,
        transcription_result,
        evidence_result,
        classification_result,
    )


def run_agent(
    tmp_path: Path,
    **input_options,
):
    results = create_inputs(tmp_path, **input_options)
    agent = ValidationAgent(
        settings=Settings(
            _env_file=None,
            enable_gemini_linguistic_analysis=False,
            max_reanalysis_retries=1,
        )
    )
    return agent.process(*results)


def test_agent_accepts_supported_consistent_prediction(
    tmp_path: Path,
) -> None:
    result = run_agent(tmp_path)

    assert result.decision == ValidationDecision.ACCEPT
    assert result.predicted_accent == "us"
    assert result.reasons
    assert result.can_continue
    assert result.llm_review_status == LLMReviewStatus.NOT_REQUESTED


def test_agent_accepts_with_upstream_warning(
    tmp_path: Path,
) -> None:
    result = run_agent(tmp_path, upstream_warning=True)

    assert result.decision == ValidationDecision.ACCEPT_WITH_WARNING
    assert result.predicted_accent == "us"
    assert any(
        reason.rule == ValidationRule.UPSTREAM_WARNINGS
        for reason in result.reasons
    )


def test_agent_marks_close_scores_ambiguous(
    tmp_path: Path,
) -> None:
    result = run_agent(
        tmp_path,
        classifier_decision=ClassificationDecision.AMBIGUOUS,
        predicted_accent=None,
        top_score_margin=0.01,
    )

    assert result.decision == ValidationDecision.AMBIGUOUS
    assert result.predicted_accent is None
    assert any(
        reason.rule == ValidationRule.SMALL_TOP_TWO_MARGIN
        for reason in result.reasons
    )


def test_agent_rejects_insufficient_usable_speech(
    tmp_path: Path,
) -> None:
    result = run_agent(
        tmp_path,
        usable_speech_seconds=3.0,
        clean_chunk_count=0,
        word_count=2,
    )

    assert result.decision == ValidationDecision.INSUFFICIENT_EVIDENCE
    assert result.predicted_accent is None
    assert not result.can_continue


def test_agent_requests_reanalysis_for_poor_quality(
    tmp_path: Path,
) -> None:
    result = run_agent(
        tmp_path,
        media_quality_label="poor",
        media_quality_score=0.3,
        evidence_quality_label="poor",
        evidence_quality_score=0.4,
    )

    assert result.decision == ValidationDecision.REANALYZE
    assert any(
        reason.rule == ValidationRule.POOR_AUDIO_QUALITY
        for reason in result.reasons
    )


def test_agent_recommends_human_review_at_retry_limit(
    tmp_path: Path,
) -> None:
    results = create_inputs(
        tmp_path,
        media_quality_label="poor",
        media_quality_score=0.3,
        evidence_quality_label="poor",
        evidence_quality_score=0.4,
    )
    agent = ValidationAgent(
        settings=Settings(
            _env_file=None,
            enable_gemini_linguistic_analysis=False,
            max_reanalysis_retries=1,
        )
    )

    result = agent.process(*results, retry_count=1)

    assert result.decision == ValidationDecision.HUMAN_REVIEW_RECOMMENDED
    assert any(
        reason.rule == ValidationRule.RETRY_LIMIT
        for reason in result.reasons
    )


def test_agent_marks_low_chunk_agreement_ambiguous(
    tmp_path: Path,
) -> None:
    result = run_agent(
        tmp_path,
        chunk_labels=("us", "us", "canada"),
    )

    assert result.decision == ValidationDecision.AMBIGUOUS
    assert any(
        reason.rule == ValidationRule.LOW_CHUNK_AGREEMENT
        for reason in result.reasons
    )


def test_agent_sends_contradictory_chunk_evidence_to_human(
    tmp_path: Path,
) -> None:
    result = run_agent(
        tmp_path,
        chunk_labels=("canada", "canada", "us"),
    )

    assert result.decision == ValidationDecision.HUMAN_REVIEW_RECOMMENDED
    assert result.predicted_accent is None
    assert any(
        reason.rule == ValidationRule.CONTRADICTORY_EVIDENCE
        for reason in result.reasons
    )


def test_agent_recommends_human_review_for_unsupported_label(
    tmp_path: Path,
) -> None:
    media_result, transcription_result, evidence_result, classification = (
        create_inputs(tmp_path)
    )
    classification_data = classification.model_dump(mode="python")
    classification_data["decision"] = ClassificationDecision.UNKNOWN
    classification_data["predicted_accent"] = "unknown"
    classification_data["ranked_candidates"][0]["label"] = "unsupported"
    classification_data["ranked_candidates"][0]["is_supported"] = False
    classification_data["warnings"] = [
        WarningDetail(
            code="UNKNOWN_ACCENT_LABEL",
            message="The classifier returned an unsupported label.",
            agent=AgentName.ACCENT_CLASSIFICATION,
        )
    ]
    unsupported_classification = AccentClassificationResult.model_validate(
        classification_data
    )
    agent = ValidationAgent(
        settings=Settings(
            _env_file=None,
            enable_gemini_linguistic_analysis=False,
            max_reanalysis_retries=1,
        )
    )

    result = agent.process(
        media_result,
        transcription_result,
        evidence_result,
        unsupported_classification,
    )

    assert result.decision == ValidationDecision.HUMAN_REVIEW_RECOMMENDED
    assert result.predicted_accent is None
    assert any(
        reason.rule == ValidationRule.UNSUPPORTED_LABEL
        for reason in result.reasons
    )


def test_agent_does_not_allow_llm_to_change_decision(
    tmp_path: Path,
) -> None:
    class FakeLLMService:
        enabled = True

        def review(self, validation_result, evidence_result):
            del validation_result, evidence_result
            return LLMReviewResponse(
                notes=["Keep the result explicitly uncertain."],
                wording_suggestion="The evidence is inconclusive.",
            )

    results = create_inputs(
        tmp_path,
        classifier_decision=ClassificationDecision.AMBIGUOUS,
        predicted_accent=None,
        top_score_margin=0.01,
    )
    agent = ValidationAgent(
        settings=Settings(
            _env_file=None,
            enable_gemini_linguistic_analysis=False,
            max_reanalysis_retries=1,
        ),
        llm_service=FakeLLMService(),
    )

    result = agent.process(*results)

    assert result.decision == ValidationDecision.AMBIGUOUS
    assert result.predicted_accent is None
    assert result.llm_review_status == LLMReviewStatus.COMPLETED
    assert result.wording_suggestion == "The evidence is inconclusive."
