"""Deterministic validation rules for Agent 5."""

from collections import Counter
from uuid import UUID

from src.schemas.classification import (
    AccentClassificationResult,
    ClassificationDecision,
)
from src.schemas.common import AgentName, AgentStatus, WarningDetail
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.media import MediaProcessingResult
from src.schemas.transcription import TranscriptionResult
from src.schemas.validation import (
    ValidationDecision,
    ValidationReason,
    ValidationResult,
    ValidationRule,
)


class ValidationService:
    """Apply non-overridable validation rules to Agents 1-4 outputs."""

    def __init__(
        self,
        *,
        minimum_usable_speech_seconds: float = 5.0,
        minimum_chunk_agreement: float = 0.7,
        small_score_margin: float = 0.05,
        poor_audio_quality_score: float = 0.4,
        max_reanalysis_retries: int = 1,
    ) -> None:
        if minimum_usable_speech_seconds <= 0:
            raise ValueError(
                "minimum_usable_speech_seconds must be greater than zero."
            )
        if not 0 <= minimum_chunk_agreement <= 1:
            raise ValueError(
                "minimum_chunk_agreement must be between zero and one."
            )
        if small_score_margin < 0:
            raise ValueError("small_score_margin cannot be negative.")
        if not 0 <= poor_audio_quality_score <= 1:
            raise ValueError(
                "poor_audio_quality_score must be between zero and one."
            )
        if max_reanalysis_retries < 0:
            raise ValueError("max_reanalysis_retries cannot be negative.")

        self.minimum_usable_speech_seconds = minimum_usable_speech_seconds
        self.minimum_chunk_agreement = minimum_chunk_agreement
        self.small_score_margin = small_score_margin
        self.poor_audio_quality_score = poor_audio_quality_score
        self.max_reanalysis_retries = max_reanalysis_retries

    def validate(
        self,
        media_result: MediaProcessingResult,
        transcription_result: TranscriptionResult,
        evidence_result: SpeechEvidenceResult,
        classification_result: AccentClassificationResult,
        *,
        retry_count: int = 0,
    ) -> ValidationResult:
        if retry_count < 0:
            raise ValueError("retry_count cannot be negative.")

        job_id = media_result.job_id
        if len(
            {
                media_result.job_id,
                transcription_result.job_id,
                evidence_result.job_id,
                classification_result.job_id,
            }
        ) != 1:
            reason = ValidationReason(
                rule=ValidationRule.INPUT_MISMATCH,
                message=(
                    "Agent results have different job IDs; their evidence "
                    "cannot be combined safely."
                ),
                source_agents=[
                    AgentName.MEDIA_PROCESSING,
                    AgentName.TRANSCRIPTION,
                    AgentName.SPEECH_EVIDENCE,
                    AgentName.ACCENT_CLASSIFICATION,
                ],
                details={
                    "job_ids": [
                        str(media_result.job_id),
                        str(transcription_result.job_id),
                        str(evidence_result.job_id),
                        str(classification_result.job_id),
                    ]
                },
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.HUMAN_REVIEW_RECOMMENDED,
                reasons=[reason],
            )

        insufficient_reason = self._insufficient_evidence_reason(
            media_result,
            transcription_result,
            evidence_result,
            classification_result,
        )
        if insufficient_reason is not None:
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.INSUFFICIENT_EVIDENCE,
                reasons=[insufficient_reason],
            )

        taxonomy = set(classification_result.supported_taxonomy)
        top_candidate = classification_result.ranked_candidates[0]
        predicted_accent = classification_result.predicted_accent
        if (
            classification_result.decision == ClassificationDecision.UNKNOWN
            or not top_candidate.is_supported
            or (
                predicted_accent is None
                and classification_result.decision
                != ClassificationDecision.AMBIGUOUS
            )
            or (
                predicted_accent is not None
                and predicted_accent not in taxonomy
            )
        ):
            reason = ValidationReason(
                rule=ValidationRule.UNSUPPORTED_LABEL,
                message=(
                    "The classifier's leading label is outside its supported "
                    "taxonomy; no accent label is accepted."
                ),
                source_agents=[AgentName.ACCENT_CLASSIFICATION],
                details={
                    "top_label": top_candidate.label,
                    "supported_taxonomy": sorted(taxonomy),
                },
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.HUMAN_REVIEW_RECOMMENDED,
                reasons=[reason],
            )

        reasons = [
            ValidationReason(
                rule=ValidationRule.EVIDENCE_SUFFICIENT,
                message=(
                    "Usable speech, transcript, evidence, and classifier "
                    "outputs meet the minimum validation requirements."
                ),
                source_agents=[
                    AgentName.MEDIA_PROCESSING,
                    AgentName.TRANSCRIPTION,
                    AgentName.SPEECH_EVIDENCE,
                    AgentName.ACCENT_CLASSIFICATION,
                ],
                details={
                    "usable_speech_seconds": (
                        evidence_result.acoustic_evidence
                        .usable_speech_duration_seconds
                    ),
                    "clean_chunk_count": (
                        evidence_result.acoustic_evidence.clean_chunk_count
                    ),
                    "word_count": (
                        evidence_result.acoustic_evidence.total_word_count
                    ),
                },
            )
        ]

        chunk_labels = [
            prediction.label
            for prediction in classification_result.chunk_predictions
        ]
        label_counts = Counter(chunk_labels)
        highest_count = max(label_counts.values())
        most_common_labels = sorted(
            label
            for label, count in label_counts.items()
            if count == highest_count
        )
        chunk_agreement = highest_count / len(chunk_labels)

        if (
            predicted_accent is not None
            and len(most_common_labels) == 1
            and most_common_labels[0] != predicted_accent
        ):
            reason = ValidationReason(
                rule=ValidationRule.CONTRADICTORY_EVIDENCE,
                message=(
                    "The aggregate accent prediction conflicts with the "
                    "unique majority label across speech chunks."
                ),
                source_agents=[AgentName.ACCENT_CLASSIFICATION],
                details={
                    "predicted_accent": predicted_accent,
                    "majority_chunk_label": most_common_labels[0],
                    "chunk_labels": chunk_labels,
                },
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.HUMAN_REVIEW_RECOMMENDED,
                reasons=[*reasons, reason],
            )

        if (
            classification_result.decision
            == ClassificationDecision.AMBIGUOUS
            or (
                classification_result.top_score_margin is not None
                and classification_result.top_score_margin
                <= self.small_score_margin
            )
        ):
            reasons.append(
                ValidationReason(
                    rule=ValidationRule.SMALL_TOP_TWO_MARGIN,
                    message=(
                        "The top two raw classifier scores are too close "
                        "to support a single accent label."
                    ),
                    source_agents=[AgentName.ACCENT_CLASSIFICATION],
                    details={
                        "top_score_margin": (
                            classification_result.top_score_margin
                        ),
                        "threshold": self.small_score_margin,
                    },
                )
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.AMBIGUOUS,
                reasons=reasons,
            )

        if chunk_agreement < self.minimum_chunk_agreement:
            reasons.append(
                ValidationReason(
                    rule=ValidationRule.LOW_CHUNK_AGREEMENT,
                    message=(
                        "Speech chunks do not agree strongly enough on "
                        "their top accent label."
                    ),
                    source_agents=[AgentName.ACCENT_CLASSIFICATION],
                    details={
                        "agreement_ratio": round(chunk_agreement, 4),
                        "threshold": self.minimum_chunk_agreement,
                        "chunk_labels": chunk_labels,
                    },
                )
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.AMBIGUOUS,
                reasons=reasons,
            )

        media_quality = media_result.audio_quality
        evidence_quality = evidence_result.evidence_quality
        if media_quality is None or evidence_quality is None:
            raise RuntimeError(
                "Validated evidence unexpectedly omitted audio quality."
            )
        poor_quality = (
            media_quality.quality_label.casefold() == "poor"
            or (
                media_quality.quality_score is not None
                and media_quality.quality_score
                < self.poor_audio_quality_score
            )
            or evidence_quality.quality_label.casefold() == "poor"
            or evidence_quality.quality_score < 0.5
        )
        if poor_quality:
            poor_quality_reason = ValidationReason(
                rule=ValidationRule.POOR_AUDIO_QUALITY,
                message=(
                    "Technical audio or evidence quality is poor; "
                    "the result should not be accepted without another pass."
                ),
                source_agents=[
                    AgentName.MEDIA_PROCESSING,
                    AgentName.SPEECH_EVIDENCE,
                ],
                details={
                    "media_quality_label": media_quality.quality_label,
                    "media_quality_score": media_quality.quality_score,
                    "evidence_quality_label": (
                        evidence_quality.quality_label
                    ),
                    "evidence_quality_score": evidence_quality.quality_score,
                },
            )
            reasons.append(poor_quality_reason)
            if retry_count < self.max_reanalysis_retries:
                return self._build_result(
                    job_id=job_id,
                    decision=ValidationDecision.REANALYZE,
                    reasons=reasons,
                )
            reasons.append(
                ValidationReason(
                    rule=ValidationRule.RETRY_LIMIT,
                    message=(
                        "The configured reanalysis retry limit has been "
                        "reached; human review is recommended."
                    ),
                    source_agents=[AgentName.VALIDATION],
                    details={
                        "retry_count": retry_count,
                        "max_reanalysis_retries": (
                            self.max_reanalysis_retries
                        ),
                    },
                )
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.HUMAN_REVIEW_RECOMMENDED,
                reasons=reasons,
            )

        upstream_warning_codes = {
            warning.code
            for result in (
                media_result,
                transcription_result,
                evidence_result,
                classification_result,
            )
            for warning in result.warnings
        }
        if upstream_warning_codes:
            reasons.append(
                ValidationReason(
                    rule=ValidationRule.UPSTREAM_WARNINGS,
                    message=(
                        "One or more upstream agents reported quality "
                        "limitations; the supported prediction is retained "
                        "with a warning."
                    ),
                    source_agents=[
                        AgentName.MEDIA_PROCESSING,
                        AgentName.TRANSCRIPTION,
                        AgentName.SPEECH_EVIDENCE,
                        AgentName.ACCENT_CLASSIFICATION,
                    ],
                    details={
                        "warning_codes": sorted(upstream_warning_codes),
                    },
                )
            )
            return self._build_result(
                job_id=job_id,
                decision=ValidationDecision.ACCEPT_WITH_WARNING,
                predicted_accent=predicted_accent,
                reasons=reasons,
            )

        return self._build_result(
            job_id=job_id,
            decision=ValidationDecision.ACCEPT,
            predicted_accent=predicted_accent,
            reasons=reasons,
        )

    def _insufficient_evidence_reason(
        self,
        media_result: MediaProcessingResult,
        transcription_result: TranscriptionResult,
        evidence_result: SpeechEvidenceResult,
        classification_result: AccentClassificationResult,
    ) -> ValidationReason | None:
        if not all(
            result.can_continue
            for result in (
                media_result,
                transcription_result,
                evidence_result,
                classification_result,
            )
        ):
            return ValidationReason(
                rule=ValidationRule.INSUFFICIENT_USABLE_SPEECH,
                message=(
                    "At least one upstream agent stopped processing, so "
                    "there is not enough approved evidence to validate."
                ),
                source_agents=[
                    result.agent_name
                    for result in (
                        media_result,
                        transcription_result,
                        evidence_result,
                        classification_result,
                    )
                    if not result.can_continue
                ],
            )

        acoustic = evidence_result.acoustic_evidence
        quality = evidence_result.evidence_quality
        if (
            acoustic is None
            or quality is None
            or not evidence_result.evidence_items
            or acoustic.usable_speech_duration_seconds
            < self.minimum_usable_speech_seconds
            or acoustic.clean_chunk_count < 1
            or acoustic.total_word_count < 3
            or not quality.sufficient_audio
            or not quality.sufficient_transcript
            or transcription_result.transcription_quality is None
            or transcription_result.transcription_quality.empty_transcript
        ):
            usable_seconds = (
                acoustic.usable_speech_duration_seconds
                if acoustic is not None
                else 0
            )
            return ValidationReason(
                rule=ValidationRule.INSUFFICIENT_USABLE_SPEECH,
                message=(
                    "Usable speech or its traceable transcript evidence is "
                    "below the minimum required for validation."
                ),
                source_agents=[
                    AgentName.TRANSCRIPTION,
                    AgentName.SPEECH_EVIDENCE,
                ],
                details={
                    "usable_speech_seconds": usable_seconds,
                    "minimum_usable_speech_seconds": (
                        self.minimum_usable_speech_seconds
                    ),
                    "evidence_item_count": len(
                        evidence_result.evidence_items
                    ),
                },
            )

        return None

    @staticmethod
    def _build_result(
        *,
        job_id: UUID,
        decision: ValidationDecision,
        reasons: list[ValidationReason],
        predicted_accent: str | None = None,
    ) -> ValidationResult:
        warning_reasons = [
            reason
            for reason in reasons
            if reason.rule != ValidationRule.EVIDENCE_SUFFICIENT
        ]
        warnings = [
            WarningDetail(
                code=f"VALIDATION_{reason.rule.value.upper()}",
                message=reason.message,
                agent=AgentName.VALIDATION,
                details=reason.details,
            )
            for reason in warning_reasons
        ]
        if decision == ValidationDecision.INSUFFICIENT_EVIDENCE:
            status = AgentStatus.INSUFFICIENT_EVIDENCE
        elif decision == ValidationDecision.ACCEPT:
            status = AgentStatus.SUCCESS
        else:
            status = AgentStatus.SUCCESS_WITH_WARNINGS

        can_continue = decision in {
            ValidationDecision.ACCEPT,
            ValidationDecision.ACCEPT_WITH_WARNING,
            ValidationDecision.AMBIGUOUS,
            ValidationDecision.HUMAN_REVIEW_RECOMMENDED,
        }
        return ValidationResult(
            job_id=job_id,
            status=status,
            decision=decision,
            predicted_accent=predicted_accent,
            reasons=reasons,
            warnings=warnings,
            next_agent=AgentName.REPORTING if can_continue else None,
            can_continue=can_continue,
        )