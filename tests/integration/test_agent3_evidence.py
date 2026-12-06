"""Integration test for Agents 2 and 3 using real audio and ASR."""

from pathlib import Path

import pytest

from src.agents.speech_evidence_agent import (
    SpeechEvidenceAgent,
)
from src.agents.transcription_agent import (
    TranscriptionAgent,
)
from src.config.settings import Settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.media import MediaProcessingResult
from src.services.acoustic_evidence_service import (
    AcousticEvidenceService,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
)
from src.services.transcription_service import (
    TranscriptionService,
    TranscriptionServiceConfiguration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "faster-whisper-small"
)


@pytest.mark.integration
@pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=(
        "The local faster-whisper small model "
        "has not been downloaded."
    ),
)
def test_real_agent2_to_agent3_flow(
    standardized_harvard_media_result: MediaProcessingResult,
) -> None:
    settings = Settings()

    transcription_service = (
        TranscriptionService(
            settings=settings,
            configuration=(
                TranscriptionServiceConfiguration(
                    model_name="small",
                    device="cpu",
                    compute_type="int8",
                    expected_language="en",
                    beam_size=5,
                    vad_filter=False,
                )
            ),
            model_path=MODEL_PATH,
        )
    )

    transcription_agent = (
        TranscriptionAgent(
            settings=settings,
            transcription_service=(
                transcription_service
            ),
        )
    )

    transcription_result = (
        transcription_agent.process(
            standardized_harvard_media_result
        )
    )

    assert transcription_result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }

    assert transcription_result.can_continue

    linguistic_service = (
        LinguisticEvidenceService(
            settings=settings
        )
    )

    evidence_agent = SpeechEvidenceAgent(
        acoustic_service=(
            AcousticEvidenceService()
        ),
        linguistic_service=(
            linguistic_service
        ),
        minimum_usable_seconds=5.0,
        minimum_clean_chunks=1,
        minimum_words=3,
    )

    evidence_result = evidence_agent.process(
        standardized_harvard_media_result,
        transcription_result,
    )

    assert evidence_result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }

    assert evidence_result.can_continue

    assert (
        evidence_result.next_agent
        == AgentName.ACCENT_CLASSIFICATION
    )

    acoustic = (
        evidence_result.acoustic_evidence
    )

    assert acoustic is not None
    assert (
        acoustic.total_audio_duration_seconds
        > 0
    )
    assert (
        acoustic.usable_speech_duration_seconds
        > 0
    )
    assert acoustic.clean_chunk_count > 0
    assert acoustic.total_word_count > 0

    assert (
        acoustic.speaking_rate_words_per_minute
        > 0
    )

    assert 0 <= acoustic.pause_ratio <= 1
    assert acoustic.energy.mean_rms >= 0

    assert (
        evidence_result.evidence_quality
        is not None
    )

    assert evidence_result.evidence_items

    evidence_types = {
        item.evidence_type.value
        for item in evidence_result.evidence_items
    }

    assert "temporal" in evidence_types
    assert "acoustic" in evidence_types
    assert "prosodic" in evidence_types

    if settings.gemini_api_key:
        assert (
            evidence_result.linguistic_evidence
            is not None
        )

        if (
            evidence_result
            .linguistic_evidence
            .analysis_available
        ):
            assert (
                evidence_result
                .linguistic_evidence
                .provider
                == "Google Gemini"
            )