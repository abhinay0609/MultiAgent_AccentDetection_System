"""Unit tests for Agent 4: Accent Classification."""

from pathlib import Path
from uuid import uuid4

from src.agents.accent_classification_agent import (
    AccentClassificationAgent,
)
from src.config.constants import InputSourceType
from src.schemas.classification import (
    ClassificationDecision,
)
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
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
from src.services.classifier_service import (
    ACCENT_MODEL_NAME,
    ChunkModelScores,
    ClassifierModelLoadError,
    ClassifierScores,
)


class FakeClassifierService:
    def __init__(
        self,
        *,
        scores: ClassifierScores | None = None,
        error: Exception | None = None,
    ) -> None:
        self.scores = scores
        self.error = error
        self.called = False

    def classify(
        self,
        audio_path: Path,
        speech_segments: list[SpeechSegment],
    ) -> ClassifierScores:
        self.called = True
        if self.error is not None:
            raise self.error
        if self.scores is None:
            raise AssertionError("Fake scores must be configured.")
        return self.scores


def create_inputs(
    tmp_path: Path,
    *,
    include_evidence_items: bool = True,
) -> tuple[MediaProcessingResult, SpeechEvidenceResult]:
    audio_path = tmp_path / "standardized.wav"
    audio_path.write_bytes(b"test audio")
    job_id = uuid4()

    media_result = MediaProcessingResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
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
                segment_id="SEG-0001",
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
            quality_label="good",
            quality_score=0.9,
        ),
        next_agent=AgentName.TRANSCRIPTION,
        can_continue=True,
    )

    acoustic = AcousticEvidence(
        audio_path=audio_path,
        total_audio_duration_seconds=10.0,
        usable_speech_duration_seconds=8.0,
        clean_chunk_count=1,
        total_word_count=20,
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
    )
    evidence_result = SpeechEvidenceResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        acoustic_evidence=acoustic,
        evidence_quality=EvidenceQuality(
            quality_label="good",
            quality_score=0.9,
            sufficient_audio=True,
            sufficient_transcript=True,
            clean_chunk_count=1,
            limitations=[],
        ),
        evidence_items=(
            [
                EvidenceItem(
                    evidence_id="ACOU-0001",
                    evidence_type=EvidenceType.ACOUSTIC,
                    observation="Measured mean RMS energy.",
                    reliability=EvidenceReliability.HIGH,
                    numeric_value=0.1,
                    unit="normalized_rms",
                )
            ]
            if include_evidence_items
            else []
        ),
        next_agent=AgentName.ACCENT_CLASSIFICATION,
        can_continue=True,
    )
    return media_result, evidence_result


def create_scores(
    labels: tuple[str, ...],
    chunk_scores: tuple[tuple[float, ...], ...],
) -> ClassifierScores:
    return ClassifierScores(
        labels=labels,
        chunks=tuple(
            ChunkModelScores(
                start_seconds=float(index * 5),
                end_seconds=float((index + 1) * 5),
                scores=scores,
            )
            for index, scores in enumerate(chunk_scores)
        ),
        model_name=ACCENT_MODEL_NAME,
    )


def test_agent_ranks_candidates_and_returns_raw_scores(
    tmp_path: Path,
) -> None:
    media_result, evidence_result = create_inputs(tmp_path)
    service = FakeClassifierService(
        scores=create_scores(
            ("us", "canada", "england"),
            ((0.72, 0.51, 0.18),),
        )
    )

    result = AccentClassificationAgent(
        classifier_service=service
    ).process(media_result, evidence_result)

    assert result.status == AgentStatus.SUCCESS
    assert result.decision == ClassificationDecision.CLASSIFIED
    assert result.predicted_accent == "us"
    assert [item.label for item in result.ranked_candidates] == [
        "us",
        "canada",
        "england",
    ]
    assert result.ranked_candidates[0].model_score == 0.72
    assert result.score_type == "cosine_similarity"
    assert result.next_agent == AgentName.VALIDATION
    assert not hasattr(result, "confidence")


def test_agent_maps_out_of_taxonomy_top_label_to_unknown(
    tmp_path: Path,
) -> None:
    media_result, evidence_result = create_inputs(tmp_path)
    service = FakeClassifierService(
        scores=create_scores(
            ("unknown", "us", "canada"),
            ((0.81, 0.32, 0.18),),
        )
    )

    result = AccentClassificationAgent(
        classifier_service=service
    ).process(media_result, evidence_result)

    assert result.status == AgentStatus.SUCCESS_WITH_WARNINGS
    assert result.decision == ClassificationDecision.UNKNOWN
    assert result.predicted_accent == "unknown"
    assert result.ranked_candidates[0].is_supported is False
    assert result.warnings[0].code == "UNKNOWN_ACCENT_LABEL"


def test_agent_marks_close_top_two_scores_ambiguous(
    tmp_path: Path,
) -> None:
    media_result, evidence_result = create_inputs(tmp_path)
    service = FakeClassifierService(
        scores=create_scores(
            ("us", "canada", "england"),
            ((0.52, 0.49, 0.11),),
        )
    )

    result = AccentClassificationAgent(
        classifier_service=service,
        close_score_margin=0.05,
    ).process(media_result, evidence_result)

    assert result.status == AgentStatus.SUCCESS_WITH_WARNINGS
    assert result.decision == ClassificationDecision.AMBIGUOUS
    assert result.predicted_accent is None
    assert result.top_score_margin == 0.03
    assert result.warnings[0].code == "CLOSE_TOP_TWO_MODEL_SCORES"


def test_agent_marks_chunk_disagreement_ambiguous(
    tmp_path: Path,
) -> None:
    media_result, evidence_result = create_inputs(tmp_path)
    service = FakeClassifierService(
        scores=create_scores(
            ("us", "canada", "england"),
            (
                (0.90, 0.10, 0.00),
                (0.40, 0.60, 0.00),
            ),
        )
    )

    result = AccentClassificationAgent(
        classifier_service=service
    ).process(media_result, evidence_result)

    assert result.status == AgentStatus.SUCCESS_WITH_WARNINGS
    assert result.decision == ClassificationDecision.CLASSIFIED
    assert result.predicted_accent == "us"
    assert any(
        warning.code == "CHUNK_LABEL_DISAGREEMENT"
        for warning in result.warnings
    )


def test_agent_surfaces_model_load_failure(
    tmp_path: Path,
) -> None:
    media_result, evidence_result = create_inputs(tmp_path)
    service = FakeClassifierService(
        error=ClassifierModelLoadError("model files missing")
    )

    result = AccentClassificationAgent(
        classifier_service=service
    ).process(media_result, evidence_result)

    assert result.status == AgentStatus.FAILED
    assert result.errors[0].code == "ACCENT_MODEL_LOAD_FAILURE"
    assert result.errors[0].details == {
        "exception_type": "ClassifierModelLoadError"
    }


def test_agent_does_not_run_on_empty_evidence(
    tmp_path: Path,
) -> None:
    media_result, evidence_result = create_inputs(
        tmp_path,
        include_evidence_items=False,
    )
    service = FakeClassifierService(
        scores=create_scores(
            ("us", "canada"),
            ((0.7, 0.3),),
        )
    )

    result = AccentClassificationAgent(
        classifier_service=service
    ).process(media_result, evidence_result)

    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.decision == ClassificationDecision.UNAVAILABLE
    assert result.warnings[0].code == "EMPTY_CLASSIFICATION_EVIDENCE"
    assert not service.called
    assert result.supported_taxonomy == []
