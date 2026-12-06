"""Agent 3: Speech Evidence Analysis Agent."""

import time

from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    Severity,
    WarningDetail,
)
from src.schemas.evidence import (
    EvidenceItem,
    EvidenceQuality,
    EvidenceReliability,
    EvidenceStrength,
    EvidenceType,
    SpeechEvidenceResult,
)
from src.schemas.media import MediaProcessingResult
from src.schemas.transcription import TranscriptionResult
from src.services.acoustic_evidence_service import (
    AcousticEvidenceService,
    AcousticEvidenceServiceError,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
    LinguisticEvidenceServiceError,
)


class SpeechEvidenceAgent:
    def __init__(
        self,
        *,
        acoustic_service: AcousticEvidenceService | None = None,
        linguistic_service: LinguisticEvidenceService | None = None,
        minimum_usable_seconds: float = 5.0,
        minimum_clean_chunks: int = 1,
        minimum_words: int = 3,
    ) -> None:
        self.acoustic_service = (
            acoustic_service
            or AcousticEvidenceService()
        )

        self.linguistic_service = (
            linguistic_service
            or LinguisticEvidenceService()
        )

        self.minimum_usable_seconds = (
            minimum_usable_seconds
        )
        self.minimum_clean_chunks = (
            minimum_clean_chunks
        )
        self.minimum_words = minimum_words

    def process(
        self,
        media_result: MediaProcessingResult,
        transcription_result: TranscriptionResult,
    ) -> SpeechEvidenceResult:
        started_at = time.perf_counter()

        if (
            not media_result.can_continue
            or not transcription_result.can_continue
        ):
            return SpeechEvidenceResult(
                job_id=media_result.job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                warnings=[
                    WarningDetail(
                        code="UPSTREAM_AGENT_STOPPED",
                        message=(
                            "Agent 1 or Agent 2 did not approve "
                            "continued processing."
                        ),
                        agent=AgentName.SPEECH_EVIDENCE,
                    )
                ],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=round(
                    time.perf_counter()
                    - started_at,
                    4,
                ),
            )

        try:
            acoustic = self.acoustic_service.analyze(
                media_result,
                transcription_result,
            )
        except AcousticEvidenceServiceError as error:
            return self._failed(
                media_result.job_id,
                code="ACOUSTIC_EVIDENCE_FAILURE",
                message=str(error),
                started_at=started_at,
            )

        warnings: list[WarningDetail] = []

        try:
            linguistic = self.linguistic_service.analyze(
                transcription_result
            )
        except LinguisticEvidenceServiceError as error:
            linguistic = None
            warnings.append(
                WarningDetail(
                    code="LINGUISTIC_LLM_UNAVAILABLE",
                    message=(
                        "Gemini linguistic analysis failed; "
                        "deterministic evidence remains available."
                    ),
                    agent=AgentName.SPEECH_EVIDENCE,
                    details={
                        "reason": str(error),
                    },
                )
            )

        limitations: list[str] = [
            (
                "Pitch and energy are descriptive measurements; "
                "they do not independently identify an accent."
            ),
            (
                "Speaking rate and pause ratio vary by speaker, "
                "recording context, and reading style."
            ),
        ]

        if (
            linguistic is None
            or not linguistic.analysis_available
        ):
            limitations.append(
                "LLM-based linguistic observations were unavailable."
            )

        sufficient_audio = (
            acoustic.usable_speech_duration_seconds
            >= self.minimum_usable_seconds
        )

        sufficient_transcript = (
            acoustic.total_word_count
            >= self.minimum_words
        )

        sufficient_chunks = (
            acoustic.clean_chunk_count
            >= self.minimum_clean_chunks
        )

        quality_score = self._quality_score(
            sufficient_audio=sufficient_audio,
            sufficient_transcript=sufficient_transcript,
            sufficient_chunks=sufficient_chunks,
            pause_ratio=acoustic.pause_ratio,
        )

        quality_label = (
            "good"
            if quality_score >= 0.75
            else "moderate"
            if quality_score >= 0.50
            else "poor"
        )

        quality = EvidenceQuality(
            quality_label=quality_label,
            quality_score=quality_score,
            sufficient_audio=sufficient_audio,
            sufficient_transcript=sufficient_transcript,
            clean_chunk_count=(
                acoustic.clean_chunk_count
            ),
            limitations=limitations,
        )

        evidence_items = self._build_items(
            acoustic
        )

        if linguistic is not None:
            for index, observation in enumerate(
                linguistic.observations,
                start=1,
            ):
                evidence_items.append(
                    EvidenceItem(
                        evidence_id=(
                            f"LING-{index:04d}"
                        ),
                        evidence_type=(
                            EvidenceType.LINGUISTIC
                        ),
                        observation=(
                            observation.observation
                        ),
                        strength=(
                            EvidenceStrength.WEAK
                        ),
                        reliability=(
                            observation.reliability
                        ),
                        source_segment_ids=(
                            observation
                            .source_segment_ids
                        ),
                        limitation=(
                            observation.limitation
                        ),
                    )
                )

        if not (
            sufficient_audio
            and sufficient_transcript
            and sufficient_chunks
        ):
            warnings.append(
                WarningDetail(
                    code="INSUFFICIENT_EVIDENCE_QUALITY",
                    message=(
                        "The available speech or transcript evidence "
                        "does not meet the minimum Agent 3 threshold."
                    ),
                    agent=AgentName.SPEECH_EVIDENCE,
                )
            )

            return SpeechEvidenceResult(
                job_id=media_result.job_id,
                status=(
                    AgentStatus
                    .INSUFFICIENT_EVIDENCE
                ),
                acoustic_evidence=acoustic,
                linguistic_evidence=linguistic,
                evidence_items=evidence_items,
                evidence_quality=quality,
                warnings=warnings,
                errors=[],
                next_agent=None,
                can_continue=False,
                processing_time_seconds=round(
                    time.perf_counter()
                    - started_at,
                    4,
                ),
            )

        status = (
            AgentStatus.SUCCESS_WITH_WARNINGS
            if warnings
            else AgentStatus.SUCCESS
        )

        return SpeechEvidenceResult(
            job_id=media_result.job_id,
            status=status,
            acoustic_evidence=acoustic,
            linguistic_evidence=linguistic,
            evidence_items=evidence_items,
            evidence_quality=quality,
            warnings=warnings,
            errors=[],
            next_agent=(
                AgentName.ACCENT_CLASSIFICATION
            ),
            can_continue=True,
            processing_time_seconds=round(
                time.perf_counter()
                - started_at,
                4,
            ),
        )

    @staticmethod
    def _quality_score(
        *,
        sufficient_audio: bool,
        sufficient_transcript: bool,
        sufficient_chunks: bool,
        pause_ratio: float,
    ) -> float:
        score = 0.0
        score += 0.35 if sufficient_audio else 0.0
        score += 0.35 if sufficient_transcript else 0.0
        score += 0.20 if sufficient_chunks else 0.0
        score += (
            0.10
            if pause_ratio <= 0.70
            else 0.0
        )

        return round(
            score,
            4,
        )

    @staticmethod
    def _build_items(
        acoustic,
    ) -> list[EvidenceItem]:
        return [
            EvidenceItem(
                evidence_id="TEMP-0001",
                evidence_type=(
                    EvidenceType.TEMPORAL
                ),
                observation=(
                    "Measured usable speech duration."
                ),
                reliability=(
                    EvidenceReliability.HIGH
                ),
                numeric_value=(
                    acoustic
                    .usable_speech_duration_seconds
                ),
                unit="seconds",
            ),
            EvidenceItem(
                evidence_id="TEMP-0002",
                evidence_type=(
                    EvidenceType.TEMPORAL
                ),
                observation=(
                    "Measured speaking rate from usable "
                    "transcript words and duration."
                ),
                reliability=(
                    EvidenceReliability.MODERATE
                ),
                numeric_value=(
                    acoustic
                    .speaking_rate_words_per_minute
                ),
                unit="words_per_minute",
                limitation=(
                    "Speaking rate varies with speaker and context."
                ),
            ),
            EvidenceItem(
                evidence_id="TEMP-0003",
                evidence_type=(
                    EvidenceType.TEMPORAL
                ),
                observation="Measured pause ratio.",
                reliability=(
                    EvidenceReliability.MODERATE
                ),
                numeric_value=(
                    acoustic.pause_ratio
                ),
                unit="ratio",
            ),
            EvidenceItem(
                evidence_id="PROS-0001",
                evidence_type=(
                    EvidenceType.PROSODIC
                ),
                observation=(
                    "Measured median pitch across detected frames."
                ),
                reliability=(
                    EvidenceReliability.MODERATE
                ),
                numeric_value=(
                    acoustic.pitch.median_hz
                ),
                unit="Hz",
                limitation=(
                    "Pitch is descriptive and is not an accent label."
                ),
            ),
            EvidenceItem(
                evidence_id="ACOU-0001",
                evidence_type=(
                    EvidenceType.ACOUSTIC
                ),
                observation=(
                    "Measured mean RMS energy."
                ),
                reliability=(
                    EvidenceReliability.HIGH
                ),
                numeric_value=(
                    acoustic.energy.mean_rms
                ),
                unit="normalized_rms",
            ),
        ]

    @staticmethod
    def _failed(
        job_id,
        *,
        code: str,
        message: str,
        started_at: float,
    ) -> SpeechEvidenceResult:
        return SpeechEvidenceResult(
            job_id=job_id,
            status=AgentStatus.FAILED,
            errors=[
                ErrorDetail(
                    code=code,
                    message=message,
                    severity=Severity.ERROR,
                    agent=AgentName.SPEECH_EVIDENCE,
                    recoverable=True,
                )
            ],
            next_agent=None,
            can_continue=False,
            processing_time_seconds=round(
                time.perf_counter()
                - started_at,
                4,
            ),
        )