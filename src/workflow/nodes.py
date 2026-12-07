"""LangGraph node adapters for the six workflow agents."""

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from src.agents.accent_classification_agent import AccentClassificationAgent
from src.agents.media_processing_agent import MediaProcessingAgent
from src.agents.reporting_agent import ReportingAgent
from src.agents.speech_evidence_agent import SpeechEvidenceAgent
from src.agents.transcription_agent import TranscriptionAgent
from src.agents.validation_agent import ValidationAgent
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    WarningDetail,
    WorkflowStatus,
    utc_now,
)
from src.schemas.state import AccentAnalysisState
from src.utils.logging import get_logger, log_agent_event


@dataclass(slots=True)
class WorkflowAgents:
    """Agent instances used by a compiled workflow."""

    media: MediaProcessingAgent
    transcription: TranscriptionAgent
    evidence: SpeechEvidenceAgent
    classification: AccentClassificationAgent
    validation: ValidationAgent
    reporting: ReportingAgent


class WorkflowAgentResult(Protocol):
    status: AgentStatus
    warnings: list[WarningDetail]


class WorkflowNodes:
    """Call agents and return typed LangGraph state updates."""

    def __init__(self, agents: WorkflowAgents) -> None:
        self.agents = agents
        self.logger = get_logger(__name__)

    def media(self, state: AccentAnalysisState) -> dict[str, Any]:
        if state.media_request is None:
            raise RuntimeError("The workflow has no media request.")
        self._log_start(state, AgentName.MEDIA_PROCESSING)
        result = self.agents.media.process(state.media_request)
        return self._record_result(
            state,
            AgentName.MEDIA_PROCESSING,
            "media_result",
            result,
        )

    def transcription(self, state: AccentAnalysisState) -> dict[str, Any]:
        if state.media_result is None:
            raise RuntimeError("Agent 1 result is missing.")
        self._log_start(state, AgentName.TRANSCRIPTION)
        result = self.agents.transcription.process(state.media_result)
        return self._record_result(
            state,
            AgentName.TRANSCRIPTION,
            "transcription_result",
            result,
        )

    def evidence(self, state: AccentAnalysisState) -> dict[str, Any]:
        if state.media_result is None or state.transcription_result is None:
            raise RuntimeError("Agent 1 or Agent 2 result is missing.")
        self._log_start(state, AgentName.SPEECH_EVIDENCE)
        result = self.agents.evidence.process(
            state.media_result,
            state.transcription_result,
        )
        return self._record_result(
            state,
            AgentName.SPEECH_EVIDENCE,
            "evidence_result",
            result,
        )

    def classification(self, state: AccentAnalysisState) -> dict[str, Any]:
        if state.media_result is None or state.evidence_result is None:
            raise RuntimeError("Agent 1 or Agent 3 result is missing.")
        self._log_start(state, AgentName.ACCENT_CLASSIFICATION)
        result = self.agents.classification.process(
            state.media_result,
            state.evidence_result,
        )
        return self._record_result(
            state,
            AgentName.ACCENT_CLASSIFICATION,
            "classification_result",
            result,
        )

    def validation(self, state: AccentAnalysisState) -> dict[str, Any]:
        if (
            state.media_result is None
            or state.transcription_result is None
            or state.evidence_result is None
            or state.classification_result is None
        ):
            raise RuntimeError("An upstream result required by Agent 5 is missing.")
        self._log_start(state, AgentName.VALIDATION)
        result = self.agents.validation.process(
            state.media_result,
            state.transcription_result,
            state.evidence_result,
            state.classification_result,
            retry_count=state.job.retry_count,
        )
        return self._record_result(
            state,
            AgentName.VALIDATION,
            "validation_result",
            result,
        )

    def reporting(self, state: AccentAnalysisState) -> dict[str, Any]:
        if (
            state.validation_result is None
            or state.classification_result is None
            or state.evidence_result is None
        ):
            raise RuntimeError("An input required by Agent 6 is missing.")
        self._log_start(state, AgentName.REPORTING)
        result = self.agents.reporting.process(
            state.validation_result,
            state.classification_result,
            state.evidence_result,
        )
        return self._record_result(
            state,
            AgentName.REPORTING,
            "report_result",
            result,
            workflow_complete=True,
        )

    def schedule_reanalysis(self, state: AccentAnalysisState) -> dict[str, Any]:
        job = state.job.model_copy(deep=True)
        job.increment_retry()
        job.current_agent = AgentName.MEDIA_PROCESSING
        job.status = WorkflowStatus.PROCESSING
        audit_event = {
            "event_name": "reanalysis_scheduled",
            "agent_name": AgentName.VALIDATION.value,
            "timestamp": utc_now().isoformat(),
            "details": {"retry_count": job.retry_count},
        }
        log_agent_event(
            self.logger,
            message="Controlled workflow reanalysis scheduled.",
            job_id=job.job_id,
            agent_name=AgentName.VALIDATION.value,
            event_name="reanalysis_scheduled",
        )
        return {
            "job": job,
            "audit_log": [*state.audit_log, audit_event],
        }

    def _log_start(
        self,
        state: AccentAnalysisState,
        agent_name: AgentName,
    ) -> None:
        log_agent_event(
            self.logger,
            message=f"{agent_name.value} started.",
            job_id=state.job.job_id,
            agent_name=agent_name.value,
            event_name="agent_started",
        )

    def _record_result(
        self,
        state: AccentAnalysisState,
        agent_name: AgentName,
        state_key: str,
        result: WorkflowAgentResult,
        *,
        workflow_complete: bool = False,
    ) -> dict[str, Any]:
        status = result.status
        if not isinstance(status, AgentStatus):
            raise TypeError("Agent result has an invalid status.")

        warnings = self._merge_records(
            state.warnings,
            result.warnings,
            WarningDetail,
        )
        errors = self._merge_records(
            state.errors,
            getattr(result, "errors", []),
            ErrorDetail,
        )
        job = state.job.model_copy(deep=True)
        job.current_agent = agent_name
        job.status = (
            WorkflowStatus.COMPLETED_WITH_WARNINGS
            if workflow_complete
            and status == AgentStatus.SUCCESS_WITH_WARNINGS
            else WorkflowStatus.COMPLETED
            if workflow_complete
            else WorkflowStatus.PROCESSING
        )
        job.touch()

        audit_event = {
            "event_name": "agent_completed",
            "agent_name": agent_name.value,
            "timestamp": utc_now().isoformat(),
            "details": {"status": status.value},
        }
        log_agent_event(
            self.logger,
            message=f"{agent_name.value} completed with {status.value}.",
            job_id=job.job_id,
            agent_name=agent_name.value,
            event_name="agent_completed",
            level=(
                logging.WARNING
                if status
                not in {
                    AgentStatus.SUCCESS,
                    AgentStatus.SUCCESS_WITH_WARNINGS,
                }
                else logging.INFO
            ),
        )
        return {
            state_key: result,
            "job": job,
            "warnings": warnings,
            "errors": errors,
            "audit_log": [*state.audit_log, audit_event],
        }

    @staticmethod
    def _merge_records(
        existing: list[Any],
        new_records: list[Any],
        record_type: type[WarningDetail] | type[ErrorDetail],
    ) -> list[Any]:
        merged = list(existing)
        known = {
            (record.code, record.agent, record.message)
            for record in merged
            if isinstance(record, record_type)
        }
        for record in new_records:
            if not isinstance(record, record_type):
                raise TypeError(
                    f"Expected {record_type.__name__} from an agent."
                )
            key = (record.code, record.agent, record.message)
            if key not in known:
                merged.append(record)
                known.add(key)
        return merged