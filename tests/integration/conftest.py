from pathlib import Path

import pytest

from src.agents.media_processing_agent import (
    MediaProcessingAgent,
)
from src.config.constants import (
    InputSourceType,
)
from src.config.settings import Settings
from src.schemas.common import AgentStatus
from src.schemas.media import (
    MediaProcessingRequest,
    MediaProcessingResult,
)
from src.services.ffmpeg_service import (
    FFmpegService,
)
from src.services.vad_service import (
    VADConfiguration,
    VADService,
)
from src.utils.job_paths import (
    JobPathManager,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_AUDIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "test_samples"
    / "harvard.wav"
)


@pytest.fixture
def standardized_harvard_media_result(
    tmp_path: Path,
) -> MediaProcessingResult:
    settings = Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        min_usable_speech_seconds=5.0,
    )
    ffmpeg_service = FFmpegService(
        settings=settings
    )
    media_agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=ffmpeg_service,
        vad_service=VADService(
            settings=settings,
            configuration=VADConfiguration(
                top_db=30.0,
                minimum_segment_duration_seconds=0.20,
                merge_gap_seconds=0.40,
            ),
        ),
        job_path_manager=JobPathManager(
            settings.jobs_directory
        ),
    )

    media_result = media_agent.process(
        MediaProcessingRequest(
            source_type=InputSourceType.LOCAL_FILE,
            local_file_path=INPUT_AUDIO_PATH,
            original_filename=INPUT_AUDIO_PATH.name,
        )
    )

    assert media_result.status in {
        AgentStatus.SUCCESS,
        AgentStatus.SUCCESS_WITH_WARNINGS,
    }
    assert media_result.can_continue
    assert media_result.standardized_audio_path is not None
    assert media_result.standardized_audio_path.is_file()
    return media_result
