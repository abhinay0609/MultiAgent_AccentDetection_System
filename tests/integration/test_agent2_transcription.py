"""Real-model integration test for Agent 2."""

from pathlib import Path

import pytest

from src.agents.transcription_agent import (
    TranscriptionAgent,
)
from src.config.settings import Settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.media import MediaProcessingResult
from src.services.transcription_service import (
    TranscriptionService,
    TranscriptionServiceConfiguration,
)

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "faster-whisper-small"
)


@pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=(
        "Local faster-whisper small model "
        "has not been downloaded."
    ),
)
def test_real_english_transcription(
    standardized_harvard_media_result: MediaProcessingResult,
) -> None:
    settings = Settings(
        _env_file=None,
    )

    service = TranscriptionService(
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

    agent = TranscriptionAgent(
        settings=settings,
        transcription_service=service,
    )

    result = agent.process(
        standardized_harvard_media_result
    )

    assert result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }

    assert result.can_continue

    assert (
        result.next_agent
        == AgentName.SPEECH_EVIDENCE
    )

    assert result.language is not None

    assert (
        result.language.detected_language
        == "en"
    )

    assert result.segments

    assert result.display_transcript

    assert (
        result.transcription_quality
        is not None
    )

    assert (
        result.transcription_quality
        .total_word_count
        > 0
    )

    for previous, current in zip(
        result.segments,
        result.segments[1:],
    ):
        assert (
            current.start_seconds
            >= previous.start_seconds
        )