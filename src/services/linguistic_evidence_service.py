"""Gemini-backed linguistic evidence service for Agent 3."""

from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from src.config.settings import Settings, get_settings
from src.schemas.evidence import (
    EvidenceReliability,
    LinguisticEvidence,
    LinguisticObservation,
)
from src.schemas.transcription import TranscriptionResult
from src.services.llm_service import LLMService


class LinguisticEvidenceServiceError(RuntimeError):
    """Raised when Gemini linguistic analysis fails."""


class GeminiObservation(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
    )

    category: str = Field(
        min_length=1,
        max_length=100,
    )
    observation: str = Field(
        min_length=1,
        max_length=1_000,
    )
    quoted_text: str | None = Field(
        default=None,
        max_length=500,
    )
    source_segment_ids: list[str] = Field(
        default_factory=list,
    )
    reliability: EvidenceReliability
    limitation: str | None = Field(
        default=None,
        max_length=500,
    )


class GeminiLinguisticResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
    )

    observations: list[GeminiObservation] = Field(
        default_factory=list,
    )

    summary: str = Field(
        min_length=1,
        max_length=2_000,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )


class LinguisticEvidenceService:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_service: LLMService | None = None,
        client=None,
    ) -> None:
        if llm_service is not None and client is not None:
            raise ValueError(
                "Provide either llm_service or client, not both."
            )
        self.settings = (
            settings
            or (
                llm_service.settings
                if llm_service is not None
                else get_settings()
            )
        )
        self.llm_service = llm_service or LLMService(
            settings=self.settings,
            client=client,
        )
        self.model_name = self.llm_service.model_name
        self.enabled = self.llm_service.enabled
        self.client = self.llm_service.client

    def analyze(
        self,
        transcription_result: TranscriptionResult,
    ) -> LinguisticEvidence:
        if not self.enabled:
            return self._unavailable(
                "Gemini linguistic analysis is disabled."
            )

        if self.client is None:
            return self._unavailable(
                "Gemini API key is not configured."
            )

        usable_segments = [
            segment
            for segment in transcription_result.segments
            if segment.usable
        ]

        if not usable_segments:
            return self._unavailable(
                "No usable transcript segments are available."
            )

        segment_text = "\n".join(
            (
                f"{segment.segment_id} "
                f"[{segment.start_seconds:.2f}-"
                f"{segment.end_seconds:.2f}]: "
                f"{segment.text}"
            )
            for segment in usable_segments
        )

        prompt = f"""
You are analyzing transcript-only linguistic evidence.

Strict rules:
1. Do not predict or name an accent.
2. Do not infer nationality, ethnicity, identity, birthplace, or native language.
3. Do not claim to hear pronunciation, pitch, stress, vowels, consonants,
   rhythm, or intonation. You have text only.
4. Identify only directly observable vocabulary, grammar, discourse markers,
   repeated phrases, filled pauses, contractions, and wording patterns.
5. Every observation must reference one or more provided segment IDs.
6. Quote only short text that appears verbatim in the transcript.
7. If the transcript is scripted or lacks meaningful regional variation,
   explicitly state that limitation.
8. Treat linguistic observations as secondary evidence, not proof.

Transcript segments:
{segment_text}
"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=(
                        GeminiLinguisticResponse
                        .model_json_schema()
                    ),
                    temperature=0.1,
                ),
            )

            parsed = (
                response.parsed
                if isinstance(
                    response.parsed,
                    GeminiLinguisticResponse,
                )
                else GeminiLinguisticResponse.model_validate_json(
                    response.text
                )
            )

        except Exception as error:
            raise LinguisticEvidenceServiceError(
                "Gemini linguistic analysis failed."
            ) from error

        valid_segment_ids = {
            segment.segment_id
            for segment in usable_segments
        }

        observations: list[
            LinguisticObservation
        ] = []

        for observation in parsed.observations:
            valid_sources = [
                source_id
                for source_id
                in observation.source_segment_ids
                if source_id
                in valid_segment_ids
            ]

            if not valid_sources:
                continue

            observations.append(
                LinguisticObservation(
                    category=observation.category,
                    observation=(
                        observation.observation
                    ),
                    quoted_text=(
                        observation.quoted_text
                    ),
                    source_segment_ids=(
                        valid_sources
                    ),
                    reliability=(
                        observation.reliability
                    ),
                    limitation=(
                        observation.limitation
                    ),
                )
            )

        return LinguisticEvidence(
            analysis_available=True,
            provider="Google Gemini",
            model_name=self.model_name,
            observations=observations,
            summary=parsed.summary,
            limitations=parsed.limitations,
        )

    @staticmethod
    def _unavailable(
        reason: str,
    ) -> LinguisticEvidence:
        return LinguisticEvidence(
            analysis_available=False,
            provider="none",
            model_name=None,
            observations=[],
            summary=(
                "Linguistic analysis was not available."
            ),
            limitations=[reason],
        )