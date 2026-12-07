"""Optional LLM review of validation evidence and user-facing wording."""

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from src.config.settings import Settings, get_settings
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.report import ReportResult
from src.schemas.validation import ValidationResult


class LLMServiceError(RuntimeError):
    """Raised when an opted-in LLM review cannot be completed."""


class LLMReviewResponse(BaseModel):
    """Constrained review notes; this response cannot change a decision."""

    model_config = ConfigDict(extra="forbid")

    notes: list[str] = Field(default_factory=list, max_length=10)
    wording_suggestion: str | None = Field(default=None, max_length=2_000)


class LLMReportWordingResponse(BaseModel):
    """Advisory rewrite kept separate from the canonical deterministic report."""

    model_config = ConfigDict(extra="forbid")

    wording_suggestion: str = Field(min_length=1, max_length=5_000)


class LLMService:
    """Share the configured Gemini client without granting it decision power."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client=None,
    ) -> None:
        self.settings = settings or get_settings()
        self.enabled = self.settings.enable_gemini_linguistic_analysis
        self.model_name = self.settings.gemini_model
        self.client = client
        if self.enabled and self.client is None and self.settings.gemini_api_key:
            self.client = genai.Client(api_key=self.settings.gemini_api_key)

    def review(
        self,
        validation_result: ValidationResult,
        evidence_result: SpeechEvidenceResult,
    ) -> LLMReviewResponse:
        if not self.enabled:
            raise LLMServiceError(
                "LLM review is disabled; opt in before requesting it."
            )
        if self.client is None:
            raise LLMServiceError(
                "LLM review is enabled but no Gemini API key is configured."
            )

        evidence_summary = {
            "quality": (
                evidence_result.evidence_quality.model_dump(mode="json")
                if evidence_result.evidence_quality is not None
                else None
            ),
            "observations": [
                {
                    "type": item.evidence_type.value,
                    "observation": item.observation,
                    "reliability": item.reliability.value,
                    "limitation": item.limitation,
                }
                for item in evidence_result.evidence_items
            ],
        }
        review_summary = {
            "decision": validation_result.decision.value,
            "label": validation_result.predicted_accent,
            "reasons": [
                reason.message for reason in validation_result.reasons
            ],
        }
        prompt = f"""
Review the evidence summary and the validation wording for clarity,
traceability, and overclaiming.

Rules:
- Do not predict, infer, confirm, or change any accent label.
- Do not infer identity, nationality, ethnicity, birthplace, or native language.
- Do not make or recommend a different validation decision.
- Report only wording/evidence limitations. If wording is already careful,
  return no notes and no suggestion.
- Any suggested wording must preserve the deterministic decision and its
  uncertainty.

Deterministic validation:
{review_summary}

Evidence:
{evidence_summary}
"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=(
                        LLMReviewResponse.model_json_schema()
                    ),
                    temperature=0.1,
                ),
            )
            if isinstance(response.parsed, LLMReviewResponse):
                return response.parsed
            return LLMReviewResponse.model_validate_json(response.text)
        except Exception as error:
            raise LLMServiceError(
                "Gemini validation review failed."
            ) from error

    def review_report_wording(
        self,
        report: ReportResult,
    ) -> LLMReportWordingResponse:
        if not self.enabled:
            raise LLMServiceError(
                "LLM report wording is disabled; opt in before requesting it."
            )
        if self.client is None:
            raise LLMServiceError(
                "LLM report wording is enabled but no Gemini API key "
                "is configured."
            )

        report_data = report.model_dump(
            mode="json",
            exclude={"llm_wording_suggestion"},
        )
        prompt = f"""
Suggest a clearer, readable rendering of this accent analysis report.
The canonical report remains authoritative; your response is an advisory
wording suggestion only.

Rules:
- Do not add, infer, or create evidence or factual claims.
- Do not change the validation decision, validated label, alternatives,
  scores, limitations, or responsible-use wording.
- Do not infer identity, nationality, ethnicity, birthplace, or native language.
- Use only information present in the supplied report.
- If wording cannot be improved without changing facts, reproduce the
  canonical readable report unchanged.

Report data:
{report_data}
"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=(
                        LLMReportWordingResponse.model_json_schema()
                    ),
                    temperature=0.1,
                ),
            )
            if isinstance(response.parsed, LLMReportWordingResponse):
                return response.parsed
            return LLMReportWordingResponse.model_validate_json(response.text)
        except Exception as error:
            raise LLMServiceError(
                "Gemini report wording review failed."
            ) from error