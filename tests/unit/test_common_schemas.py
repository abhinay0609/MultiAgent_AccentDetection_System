import pytest
from pydantic import ValidationError

from src.config.constants import InputSourceType
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    JobMetadata,
    Severity,
    WarningDetail,
    WorkflowStatus,
)
from src.schemas.state import AccentAnalysisState


def test_job_metadata_defaults() -> None:
    job = JobMetadata()

    assert job.status == WorkflowStatus.CREATED
    assert job.retry_count == 0
    assert job.job_id is not None
    assert job.current_agent is None


def test_public_url_job_metadata() -> None:
    job = JobMetadata(
        source_type=InputSourceType.PUBLIC_URL,
        source_name=(
            "https://www.youtube.com/"
            "watch?v=example"
        ),
    )

    assert (
        job.source_type
        == InputSourceType.PUBLIC_URL
    )


def test_job_can_start_agent() -> None:
    job = JobMetadata()

    job.start_agent(
        AgentName.MEDIA_PROCESSING
    )

    assert (
        job.current_agent
        == AgentName.MEDIA_PROCESSING
    )
    assert (
        job.status
        == WorkflowStatus.PROCESSING
    )


def test_warning_detail_validation() -> None:
    warning = WarningDetail(
        code="SHORT_AUDIO",
        message="Usable speech is limited.",
        severity=Severity.WARNING,
        agent=AgentName.MEDIA_PROCESSING,
    )

    assert warning.code == "SHORT_AUDIO"


def test_empty_warning_code_is_rejected() -> None:
    with pytest.raises(
        ValidationError
    ):
        WarningDetail(
            code="",
            message="Invalid warning.",
        )


def test_state_accepts_warning_error_and_audit() -> None:
    state = AccentAnalysisState()

    state.add_warning(
        WarningDetail(
            code="LOW_AUDIO_QUALITY",
            message="Background noise detected.",
        )
    )

    state.add_error(
        ErrorDetail(
            code="TEST_ERROR",
            message="Test error.",
            recoverable=True,
        )
    )

    state.add_audit_event(
        "test_event",
        agent_name="foundation",
        details={"status": "ok"},
    )

    assert state.has_warnings is True
    assert state.has_errors is True
    assert len(state.audit_log) == 1


def test_agent_status_values() -> None:
    assert (
        AgentStatus.SUCCESS.value
        == "success"
    )
    assert (
        AgentStatus.INSUFFICIENT_EVIDENCE.value
        == "insufficient_evidence"
    )