from src.config.constants import InputSourceType
from src.config.settings import Settings
from src.schemas.common import JobMetadata
from src.schemas.state import AccentAnalysisState
from src.utils.files import classify_public_url
from src.utils.job_paths import JobPathManager
from src.utils.logging import (
    configure_logging,
    get_logger,
    log_agent_event,
)


def test_foundation_components_work_together(
    tmp_path,
) -> None:
    settings = Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        log_level="DEBUG",
    )

    settings.ensure_runtime_directories()

    log_file = configure_logging(
        settings.log_level,
        settings.logs_directory,
    )

    source_url = (
        "https://www.youtube.com/"
        "watch?v=example"
    )

    job = JobMetadata(
        source_type=InputSourceType.PUBLIC_URL,
        source_name=source_url,
    )

    state = AccentAnalysisState(
        job=job,
        input_source=source_url,
        input_type=classify_public_url(
            source_url
        ).value,
    )

    path_manager = JobPathManager(
        settings.jobs_directory
    )

    paths = path_manager.create_job_paths(
        state.job.job_id
    )

    logger = get_logger(
        "tests.foundation"
    )

    log_agent_event(
        logger,
        message="Foundation test completed.",
        job_id=state.job.job_id,
        agent_name="foundation",
        event_name="test_completed",
    )

    assert paths.download.is_dir()
    assert paths.working.is_dir()
    assert state.input_type == "youtube"
    assert log_file.is_file()