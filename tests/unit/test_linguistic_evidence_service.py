"""Unit tests for Gemini linguistic evidence analysis."""

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from src.config.settings import Settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.evidence import (
    EvidenceReliability,
)
from src.schemas.transcription import (
    LanguageDetection,
    TranscriptionQuality,
    TranscriptionResult,
    TranscriptSegment,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
)


class FakeModelsAPI:
    """Fake implementation of client.models.generate_content."""

    def __init__(
        self,
        response,
    ) -> None:
        self.response = response
        self.calls = []

    def generate_content(
        self,
        *,
        model,
        contents,
        config,
    ):
        self.calls.append(
            {
                "model": model,
                "contents": contents,
                "config": config,
            }
        )

        return self.response


class FakeGeminiClient:
    def __init__(
        self,
        response,
    ) -> None:
        self.models = FakeModelsAPI(
            response
        )


def create_transcription_result(
    *,
    segment_usable: bool = True,
) -> TranscriptionResult:
    text = (
        "Tacos al pastor are my favorite, "
        "and maybe we can meet later."
    )

    segment = TranscriptSegment(
        segment_id="TRANS-0001",
        segment_index=0,
        start_seconds=0.0,
        end_seconds=5.0,
        duration_seconds=5.0,
        text=text,
        average_log_probability=-0.20,
        no_speech_probability=0.01,
        compression_ratio=1.10,
        temperature=0.0,
        word_count=len(
            text.split()
        ),
        low_confidence=False,
        usable=segment_usable,
        exclusion_reason=(
            None
            if segment_usable
            else "not_usable_for_evidence"
        ),
    )

    return TranscriptionResult(
        job_id=uuid4(),
        status=AgentStatus.SUCCESS,
        model_name="small.en",
        model_device="cpu",
        compute_type="int8",
        input_audio_path=Path(
            "standardized.wav"
        ),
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
            total_audio_duration_seconds=5.0,
            transcribed_duration_seconds=5.0,
            transcript_coverage_ratio=1.0,
            segment_count=1,
            usable_segment_count=int(
                segment_usable
            ),
            low_confidence_segment_count=0,
            excluded_segment_count=int(
                not segment_usable
            ),
            total_word_count=len(
                text.split()
            ),
            average_segment_log_probability=-0.20,
            average_no_speech_probability=0.01,
            empty_transcript=False,
            quality_label="good",
            quality_score=0.95,
        ),
        next_agent=AgentName.SPEECH_EVIDENCE,
        can_continue=True,
    )


def create_settings(
    tmp_path,
    *,
    enabled: bool = True,
    api_key: str | None = "test-key",
) -> Settings:
    return Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        gemini_api_key=api_key,
        gemini_model="gemini-2.5-flash",
        enable_gemini_linguistic_analysis=enabled,
    )


def test_returns_structured_gemini_observations(
    tmp_path,
) -> None:
    response_payload = {
        "observations": [
            {
                "category": "vocabulary",
                "observation": (
                    "The phrase contains a named food item."
                ),
                "quoted_text": "Tacos al pastor",
                "source_segment_ids": [
                    "TRANS-0001"
                ],
                "reliability": "high",
                "limitation": (
                    "A food reference does not identify an accent."
                ),
            }
        ],
        "summary": (
            "The transcript contains a food reference and "
            "ordinary conversational wording."
        ),
        "limitations": [
            (
                "Transcript wording alone cannot establish "
                "a speaker's accent."
            )
        ],
    }

    fake_response = SimpleNamespace(
        parsed=None,
        text=json.dumps(
            response_payload
        ),
    )

    fake_client = FakeGeminiClient(
        fake_response
    )

    service = LinguisticEvidenceService(
        settings=create_settings(
            tmp_path
        ),
        client=fake_client,
    )

    result = service.analyze(
        create_transcription_result()
    )

    assert result.analysis_available
    assert result.provider == "Google Gemini"
    assert result.model_name == "gemini-2.5-flash"
    assert len(result.observations) == 1

    observation = result.observations[0]

    assert observation.category == "vocabulary"
    assert (
        observation.reliability
        == EvidenceReliability.HIGH
    )
    assert observation.source_segment_ids == [
        "TRANS-0001"
    ]

    call = fake_client.models.calls[0]

    assert (
        "Do not predict or name an accent"
        in call["contents"]
    )

    assert (
        "TRANS-0001"
        in call["contents"]
    )


def test_invalid_source_segment_is_removed(
    tmp_path,
) -> None:
    response_payload = {
        "observations": [
            {
                "category": "vocabulary",
                "observation": (
                    "Unsupported observation."
                ),
                "quoted_text": "example",
                "source_segment_ids": [
                    "UNKNOWN-SEGMENT"
                ],
                "reliability": "low",
                "limitation": None,
            }
        ],
        "summary": "No reliable observation.",
        "limitations": [
            "The source reference was invalid."
        ],
    }

    fake_client = FakeGeminiClient(
        SimpleNamespace(
            parsed=None,
            text=json.dumps(
                response_payload
            ),
        )
    )

    service = LinguisticEvidenceService(
        settings=create_settings(
            tmp_path
        ),
        client=fake_client,
    )

    result = service.analyze(
        create_transcription_result()
    )

    assert result.analysis_available
    assert result.observations == []


def test_disabled_gemini_returns_unavailable(
    tmp_path,
) -> None:
    service = LinguisticEvidenceService(
        settings=create_settings(
            tmp_path,
            enabled=False,
        ),
        client=None,
    )

    result = service.analyze(
        create_transcription_result()
    )

    assert not result.analysis_available
    assert result.provider == "none"
    assert result.observations == []

    assert any(
        "disabled" in limitation.lower()
        for limitation in result.limitations
    )


def test_missing_api_key_returns_unavailable(
    tmp_path,
) -> None:
    service = LinguisticEvidenceService(
        settings=create_settings(
            tmp_path,
            api_key=None,
        ),
        client=None,
    )

    result = service.analyze(
        create_transcription_result()
    )

    assert not result.analysis_available

    assert any(
        "api key" in limitation.lower()
        for limitation in result.limitations
    )


def test_no_usable_segments_returns_unavailable(
    tmp_path,
) -> None:
    transcription_result = (
        create_transcription_result(
            segment_usable=False,
        )
    )

    fake_client = FakeGeminiClient(
        SimpleNamespace(
            parsed=None,
            text="{}",
        )
    )

    service = LinguisticEvidenceService(
        settings=create_settings(
            tmp_path
        ),
        client=fake_client,
    )

    result = service.analyze(
        transcription_result
    )

    assert not result.analysis_available
    assert fake_client.models.calls == []