"""Agent 5: deterministic critic and validation agent."""

import time

from src.config.settings import Settings, get_settings
from src.schemas.classification import AccentClassificationResult
from src.schemas.common import AgentName, AgentStatus, WarningDetail
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.media import MediaProcessingResult
from src.schemas.transcription import TranscriptionResult
from src.schemas.validation import LLMReviewStatus, ValidationResult
from src.services.llm_service import LLMService, LLMServiceError
from src.services.validation_service import ValidationService


class ValidationAgent:
    """Validate all previous agent results and preserve their decision trace."""

    def __init__(
        self,
        *,
        validation_service: ValidationService | None = None,
        llm_service: LLMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.validation_service = validation_service or ValidationService(
            max_reanalysis_retries=self.settings.max_reanalysis_retries
        )
        self.llm_service = llm_service or LLMService(
            settings=self.settings
        )

    def process(
        self,
        media_result: MediaProcessingResult,
        transcription_result: TranscriptionResult,
        evidence_result: SpeechEvidenceResult,
        classification_result: AccentClassificationResult,
        *,
        retry_count: int = 0,
    ) -> ValidationResult:
        started_at = time.perf_counter()
        result = self.validation_service.validate(
            media_result,
            transcription_result,
            evidence_result,
            classification_result,
            retry_count=retry_count,
        )
        if self.llm_service.enabled:
            try:
                review = self.llm_service.review(result, evidence_result)
                result.llm_review_status = LLMReviewStatus.COMPLETED
                result.llm_review_notes = review.notes
                result.wording_suggestion = review.wording_suggestion
            except LLMServiceError as error:
                result.llm_review_status = LLMReviewStatus.UNAVAILABLE
                result.warnings.append(
                    WarningDetail(
                        code="LLM_VALIDATION_REVIEW_UNAVAILABLE",
                        message=str(error),
                        agent=AgentName.VALIDATION,
                    )
                )
                if result.status == AgentStatus.SUCCESS:
                    result.status = AgentStatus.SUCCESS_WITH_WARNINGS
        result.processing_time_seconds = round(
            time.perf_counter() - started_at,
            4,
        )
        return result