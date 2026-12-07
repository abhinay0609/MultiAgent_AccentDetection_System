"""Agent 6: explainable structured and readable reporting."""

import time

from src.config.settings import Settings, get_settings
from src.schemas.classification import AccentClassificationResult
from src.schemas.common import AgentName, AgentStatus, WarningDetail
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.report import ReportResult
from src.schemas.validation import LLMReviewStatus, ValidationResult
from src.services.llm_service import LLMService, LLMServiceError
from src.services.report_service import ReportService


class ReportingAgent:
    """Report Agent 5's result without adding or changing evidence."""

    def __init__(
        self,
        *,
        report_service: ReportService | None = None,
        llm_service: LLMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.report_service = report_service or ReportService()
        self.llm_service = llm_service or LLMService(
            settings=self.settings
        )

    def process(
        self,
        validation_result: ValidationResult,
        classification_result: AccentClassificationResult,
        evidence_result: SpeechEvidenceResult,
    ) -> ReportResult:
        started_at = time.perf_counter()
        result = self.report_service.create_report(
            validation_result,
            classification_result,
            evidence_result,
        )
        if self.llm_service.enabled:
            try:
                wording = self.llm_service.review_report_wording(result)
                result.llm_review_status = LLMReviewStatus.COMPLETED
                result.llm_wording_suggestion = wording.wording_suggestion
            except LLMServiceError as error:
                result.llm_review_status = LLMReviewStatus.UNAVAILABLE
                result.warnings.append(
                    WarningDetail(
                        code="LLM_REPORT_WORDING_UNAVAILABLE",
                        message=str(error),
                        agent=AgentName.REPORTING,
                    )
                )
                result.status = AgentStatus.SUCCESS_WITH_WARNINGS
        result.processing_time_seconds = round(
            time.perf_counter() - started_at,
            4,
        )
        return result