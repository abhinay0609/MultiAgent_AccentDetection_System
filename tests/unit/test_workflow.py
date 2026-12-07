"""Tests for LangGraph structure and controlled validation routing."""

from uuid import uuid4

from src.config.settings import Settings
from src.schemas.common import AgentName, AgentStatus, JobMetadata, WarningDetail
from src.schemas.state import AccentAnalysisState
from src.schemas.validation import (
    ValidationDecision,
    ValidationReason,
    ValidationResult,
    ValidationRule,
)
from src.workflow.graph import build_workflow
from src.workflow.routing import route_after_validation


def create_reanalysis_state(retry_count: int) -> AccentAnalysisState:
    job_id = uuid4()
    validation_result = ValidationResult(
        job_id=job_id,
        status=AgentStatus.SUCCESS_WITH_WARNINGS,
        decision=ValidationDecision.REANALYZE,
        reasons=[
            ValidationReason(
                rule=ValidationRule.POOR_AUDIO_QUALITY,
                message="Poor quality requires one reanalysis.",
                source_agents=[AgentName.MEDIA_PROCESSING],
            )
        ],
        warnings=[
            WarningDetail(
                code="POOR_AUDIO_QUALITY",
                message="Poor quality requires one reanalysis.",
                agent=AgentName.VALIDATION,
            )
        ],
        can_continue=False,
    )
    return AccentAnalysisState(
        job=JobMetadata(job_id=job_id, retry_count=retry_count),
        validation_result=validation_result,
    )


def test_workflow_compiles_agent_nodes_and_retry_node(
    tmp_path,
) -> None:
    settings = Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        enable_gemini_linguistic_analysis=False,
        max_reanalysis_retries=1,
    )

    graph = build_workflow(settings=settings)

    assert {
        "media",
        "transcription",
        "evidence",
        "classification",
        "validation",
        "schedule_reanalysis",
        "reporting",
    }.issubset(graph.get_graph().nodes)


def test_validation_can_schedule_only_one_retry() -> None:
    assert route_after_validation(create_reanalysis_state(0)) == "retry"
    assert route_after_validation(create_reanalysis_state(1)) == "report"
