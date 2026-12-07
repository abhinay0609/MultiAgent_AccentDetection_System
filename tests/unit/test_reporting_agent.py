"""Unit tests for Agent 6 reporting."""

from pathlib import Path
from uuid import uuid4

from src.agents.reporting_agent import ReportingAgent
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
from src.schemas.report import RESPONSIBLE_USE_TEXT
from src.schemas.validation import (
    LLMReviewStatus,
    ValidationDecision,
    ValidationReason,
    ValidationResult,
    ValidationRule,
)
from src.services.llm_service import LLMReportWordingResponse


def create_results(
    tmp_path: Path,
) -> tuple[
    ValidationResult,
    AccentClassificationResult,
    SpeechEvidenceResult,
]:
    job_id = uuid4()
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"audio")
    validation_result = ValidationResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        decision=ValidationDecision.ACCEPT,
        predicted_accent="us",
        reasons=[
            ValidationReason(
                rule=ValidationRule.EVIDENCE_SUFFICIENT,
                message="Inputs met validation requirements.",
                source_agents=[
                    AgentName.SPEECH_EVIDENCE,
                    AgentName.ACCENT_CLASSIFICATION,
                ],
            )
        ],
        next_agent=AgentName.REPORTING,
        can_continue=True,
    )
    classification_result = AccentClassificationResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        decision=ClassificationDecision.CLASSIFIED,
        predicted_accent="canada",
        supported_taxonomy=["us", "canada", "england"],
        ranked_candidates=[
            AccentCandidate(
                rank=1,
                label="canada",
                model_score=0.8,
                is_supported=True,
            ),
            AccentCandidate(
                rank=2,
                label="us",
                model_score=0.65,
                is_supported=True,
            ),
            AccentCandidate(
                rank=3,
                label="england",
                model_score=0.4,
                is_supported=True,
            ),
        ],
        chunk_predictions=[
            AccentChunkPrediction(
                chunk_index=1,
                start_seconds=0.0,
                end_seconds=5.0,
                label="canada",
                model_score=0.8,
                is_supported=True,
            )
        ],
        top_score_margin=0.15,
        next_agent=AgentName.VALIDATION,
        can_continue=True,
    )
    evidence_result = SpeechEvidenceResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS,
        acoustic_evidence=AcousticEvidence(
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
        ),
        evidence_quality=EvidenceQuality(
            quality_label="good",
            quality_score=0.9,
            sufficient_audio=True,
            sufficient_transcript=True,
            clean_chunk_count=1,
            limitations=["The recording is short."],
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
    return validation_result, classification_result, evidence_result


def test_report_uses_validated_label_and_only_existing_evidence(
    tmp_path: Path,
) -> None:
    validation_result, classification_result, evidence_result = (
        create_results(tmp_path)
    )

    report = ReportingAgent(
        settings=Settings(
            _env_file=None,
            enable_gemini_linguistic_analysis=False,
        )
    ).process(
        validation_result,
        classification_result,
        evidence_result,
    )

    assert report.validated_accent == "us"
    assert [item.label for item in report.alternatives] == [
        "canada",
        "england",
    ]
    assert report.evidence_references == ["ACOU-0001"]
    assert report.limitations[0] == "The recording is short."
    assert report.responsible_use == RESPONSIBLE_USE_TEXT
    assert "identity" in report.readable_report
    assert "ACOU-0001" in report.readable_report
    assert "Measured mean RMS energy" not in report.readable_report
    assert type(report).model_validate_json(report.model_dump_json()) == report


def test_nonaccepted_validation_produces_no_accent_label(
    tmp_path: Path,
) -> None:
    validation_result, classification_result, evidence_result = (
        create_results(tmp_path)
    )
    validation_data = validation_result.model_dump(mode="python")
    validation_data.update(
        {
            "status": AgentStatus.SUCCESS_WITH_WARNINGS,
            "decision": ValidationDecision.AMBIGUOUS,
            "predicted_accent": None,
            "reasons": [
                ValidationReason(
                    rule=ValidationRule.SMALL_TOP_TWO_MARGIN,
                    message="Top scores are close.",
                    source_agents=[AgentName.ACCENT_CLASSIFICATION],
                )
            ],
            "warnings": [
                WarningDetail(
                    code="AMBIGUOUS",
                    message="No label was validated.",
                    agent=AgentName.VALIDATION,
                )
            ],
            "next_agent": AgentName.REPORTING,
            "can_continue": True,
        }
    )
    validation_result = ValidationResult.model_validate(validation_data)

    report = ReportingAgent(
        settings=Settings(
            _env_file=None,
            enable_gemini_linguistic_analysis=False,
        )
    ).process(
        validation_result,
        classification_result,
        evidence_result,
    )

    assert report.validated_accent is None
    assert "No accent label was assigned." in report.readable_report


def test_gemini_wording_is_advisory_only(
    tmp_path: Path,
) -> None:
    class FakeLLMService:
        enabled = True

        def review_report_wording(self, report):
            del report
            return LLMReportWordingResponse(
                wording_suggestion=(
                    "The validated label is us. "
                    "This suggestion is not the canonical report."
                )
            )

    validation_result, classification_result, evidence_result = (
        create_results(tmp_path)
    )
    settings = Settings(
        _env_file=None,
        enable_gemini_linguistic_analysis=False,
    )
    report = ReportingAgent(
        settings=settings,
        llm_service=FakeLLMService(),
    ).process(
        validation_result,
        classification_result,
        evidence_result,
    )

    assert report.llm_review_status == LLMReviewStatus.COMPLETED
    assert report.llm_wording_suggestion is not None
    assert report.llm_wording_suggestion not in report.readable_report
    assert report.validated_accent == "us"
