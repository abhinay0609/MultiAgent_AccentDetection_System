"""End-to-end integration test for Agents 1, 2 and 3."""

from pathlib import Path

import pytest

from src.agents.media_processing_agent import (
    MediaProcessingAgent,
)
from src.agents.speech_evidence_agent import (
    SpeechEvidenceAgent,
)
from src.agents.transcription_agent import (
    TranscriptionAgent,
)
from src.config.constants import (
    InputSourceType,
)
from src.config.settings import Settings
from src.schemas.common import (
    AgentName,
    AgentStatus,
)
from src.schemas.media import (
    MediaProcessingRequest,
)
from src.services.acoustic_evidence_service import (
    AcousticEvidenceService,
)
from src.services.ffmpeg_service import (
    FFmpegService,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
)
from src.services.transcription_service import (
    TranscriptionService,
    TranscriptionServiceConfiguration,
)
from src.services.vad_service import (
    VADConfiguration,
    VADService,
)
from src.utils.job_paths import (
    JobPathManager,
)

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "faster-whisper-small"
)

INPUT_AUDIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "test_samples"
    / "harvard.wav"
)


@pytest.mark.integration
@pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=(
        "The local faster-whisper small model is unavailable."
    ),
)
@pytest.mark.skipif(
    not INPUT_AUDIO_PATH.exists(),
    reason=(
        "data/test_samples/harvard.wav is unavailable."
    ),
)
def test_real_agent1_to_agent3_pipeline(
    tmp_path: Path,
) -> None:
    settings = Settings(
        jobs_directory=tmp_path / "jobs",
        reports_directory=(
            tmp_path
            / "reports"
        ),
        logs_directory=tmp_path / "logs",
        min_usable_speech_seconds=5.0,
    )

    ffmpeg_service = FFmpegService(
        settings=settings
    )

    vad_service = VADService(
        settings=settings,
        configuration=VADConfiguration(
            top_db=30.0,
            minimum_segment_duration_seconds=0.20,
            merge_gap_seconds=0.40,
        ),
    )

    media_agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=ffmpeg_service,
        vad_service=vad_service,
        job_path_manager=JobPathManager(
            settings.jobs_directory
        ),
    )

    media_result = media_agent.process(
        MediaProcessingRequest(
            source_type=(
                InputSourceType.LOCAL_FILE
            ),
            local_file_path=INPUT_AUDIO_PATH,
            original_filename=(
                INPUT_AUDIO_PATH.name
            ),
        )
    )

    assert media_result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }

    assert media_result.can_continue

    assert (
        media_result.standardized_audio_path
        is not None
    )

    assert (
        media_result.standardized_audio_path
        .is_file()
    )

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
            media_result
        )
    )

    assert transcription_result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }

    assert transcription_result.can_continue

    assert (
        transcription_result.next_agent
        == AgentName.SPEECH_EVIDENCE
    )

    assert transcription_result.language is not None

    assert (
        transcription_result
        .language
        .detected_language
        == "en"
    )

    assert transcription_result.segments
    assert transcription_result.display_transcript

    evidence_agent = SpeechEvidenceAgent(
        acoustic_service=(
            AcousticEvidenceService()
        ),
        linguistic_service=(
            LinguisticEvidenceService(
                settings=settings
            )
        ),
        minimum_usable_seconds=5.0,
        minimum_clean_chunks=1,
        minimum_words=3,
    )

    evidence_result = evidence_agent.process(
        media_result,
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

    acoustic = evidence_result.acoustic_evidence

    assert acoustic is not None
    assert (
        acoustic.total_audio_duration_seconds
        > 0
    )

    assert (
        acoustic.usable_speech_duration_seconds
        >= 5.0
    )

    assert acoustic.clean_chunk_count >= 1
    assert acoustic.total_word_count >= 3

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
        for item
        in evidence_result.evidence_items
    }

    assert "temporal" in evidence_types
    assert "acoustic" in evidence_types
    assert "prosodic" in evidence_types

    if (
        evidence_result.linguistic_evidence
        is not None
        and evidence_result
        .linguistic_evidence
        .analysis_available
    ):
        assert (
            evidence_result
            .linguistic_evidence
            .provider
            == "Google Gemini"
        )