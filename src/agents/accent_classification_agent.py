"""Agent 4: Accent Classification Agent."""

import math
import time
from uuid import UUID

from src.schemas.classification import (
    SUPPORTED_ACCENT_LABELS,
    AccentCandidate,
    AccentChunkPrediction,
    AccentClassificationResult,
    ClassificationDecision,
)
from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    Severity,
    WarningDetail,
)
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.media import MediaProcessingResult
from src.services.classifier_service import (
    AccentClassifierService,
    ClassifierInferenceError,
    ClassifierInputError,
    ClassifierModelLoadError,
    ClassifierScores,
    ClassifierServiceError,
    NoUsableSpeechSegmentsError,
)

CLOSE_SCORE_MARGIN = 0.05


class AccentClassificationAgent:
    """Make an accent decision from Agent 3-approved audio evidence."""

    def __init__(
        self,
        *,
        classifier_service: AccentClassifierService | None = None,
        close_score_margin: float = CLOSE_SCORE_MARGIN,
    ) -> None:
        if close_score_margin < 0:
            raise ValueError(
                "close_score_margin cannot be negative."
            )
        self.classifier_service = (
            classifier_service
            or AccentClassifierService()
        )
        self.close_score_margin = close_score_margin

    def process(
        self,
        media_result: MediaProcessingResult,
        evidence_result: SpeechEvidenceResult,
    ) -> AccentClassificationResult:
        started_at = time.perf_counter()

        if media_result.job_id != evidence_result.job_id:
            return self._failed(
                job_id=evidence_result.job_id,
                code="CLASSIFICATION_JOB_MISMATCH",
                message=(
                    "Agent 1 and Agent 3 results belong to different jobs."
                ),
                started_at=started_at,
            )

        if (
            not media_result.can_continue
            or not evidence_result.can_continue
        ):
            return self._insufficient(
                evidence_result.job_id,
                code="UPSTREAM_AGENT_STOPPED",
                message=(
                    "Accent classification requires successful media "
                    "processing and speech evidence."
                ),
                started_at=started_at,
            )

        acoustic = evidence_result.acoustic_evidence
        quality = evidence_result.evidence_quality
        if (
            acoustic is None
            or quality is None
            or not evidence_result.evidence_items
            or not quality.sufficient_audio
            or acoustic.usable_speech_duration_seconds <= 0
        ):
            return self._insufficient(
                evidence_result.job_id,
                code="EMPTY_CLASSIFICATION_EVIDENCE",
                message=(
                    "Agent 3 did not provide sufficient usable audio "
                    "evidence for classification."
                ),
                started_at=started_at,
            )

        if (
            media_result.standardized_audio_path is None
            or acoustic.audio_path.resolve()
            != media_result.standardized_audio_path.resolve()
        ):
            return self._failed(
                job_id=evidence_result.job_id,
                code="CLASSIFICATION_AUDIO_MISMATCH",
                message=(
                    "Agent 3 evidence does not reference Agent 1's "
                    "standardized audio."
                ),
                started_at=started_at,
            )

        try:
            scores = self.classifier_service.classify(
                acoustic.audio_path,
                media_result.speech_segments,
            )
            return self._build_result(
                job_id=evidence_result.job_id,
                scores=scores,
                started_at=started_at,
            )
        except NoUsableSpeechSegmentsError as error:
            return self._insufficient(
                evidence_result.job_id,
                code="NO_USABLE_CLASSIFICATION_CHUNKS",
                message=str(error),
                started_at=started_at,
            )
        except ClassifierModelLoadError as error:
            return self._failed(
                job_id=evidence_result.job_id,
                code="ACCENT_MODEL_LOAD_FAILURE",
                message=str(error),
                started_at=started_at,
                error=error,
            )
        except ClassifierInputError as error:
            return self._failed(
                job_id=evidence_result.job_id,
                code="INVALID_CLASSIFICATION_AUDIO",
                message=str(error),
                started_at=started_at,
                error=error,
                recoverable=True,
            )
        except ClassifierInferenceError as error:
            return self._failed(
                job_id=evidence_result.job_id,
                code="ACCENT_MODEL_INFERENCE_FAILURE",
                message=str(error),
                started_at=started_at,
                error=error,
                recoverable=True,
            )
        except ClassifierServiceError as error:
            return self._failed(
                job_id=evidence_result.job_id,
                code="ACCENT_CLASSIFIER_SERVICE_FAILURE",
                message=str(error),
                started_at=started_at,
                error=error,
            )
        except (
            ArithmeticError,
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            return self._failed(
                job_id=evidence_result.job_id,
                code="UNEXPECTED_CLASSIFICATION_FAILURE",
                message=(
                    "An unexpected accent classification error occurred."
                ),
                started_at=started_at,
                error=error,
            )

    def _build_result(
        self,
        *,
        job_id: UUID,
        scores: ClassifierScores,
        started_at: float,
    ) -> AccentClassificationResult:
        if (
            not scores.labels
            or not scores.chunks
            or len(set(scores.labels)) != len(scores.labels)
        ):
            raise ClassifierInferenceError(
                "The classifier returned no labels or speech chunks."
            )

        totals = {
            label: 0.0
            for label in scores.labels
        }
        total_speech_seconds = 0.0
        chunk_predictions: list[AccentChunkPrediction] = []
        chunk_labels: set[str] = set()

        for chunk_index, chunk in enumerate(
            scores.chunks,
            start=1,
        ):
            if len(chunk.scores) != len(scores.labels):
                raise ClassifierInferenceError(
                    "Classifier score count does not match model labels."
                )
            if not all(
                math.isfinite(score)
                for score in chunk.scores
            ):
                raise ClassifierInferenceError(
                    "Classifier returned non-finite model scores."
                )
            chunk_duration = (
                chunk.end_seconds - chunk.start_seconds
            )
            if (
                not math.isfinite(chunk_duration)
                or chunk_duration <= 0
            ):
                raise ClassifierInferenceError(
                    "Classifier returned invalid speech chunk timestamps."
                )
            total_speech_seconds += chunk_duration

            for label, score in zip(
                scores.labels,
                chunk.scores,
            ):
                totals[label] += score * chunk_duration

            best_index = max(
                range(len(chunk.scores)),
                key=chunk.scores.__getitem__,
            )
            best_label = scores.labels[best_index]
            best_score = chunk.scores[best_index]
            chunk_labels.add(best_label)
            chunk_predictions.append(
                AccentChunkPrediction(
                    chunk_index=chunk_index,
                    start_seconds=round(
                        chunk.start_seconds,
                        3,
                    ),
                    end_seconds=round(
                        chunk.end_seconds,
                        3,
                    ),
                    label=best_label,
                    model_score=best_score,
                    is_supported=(
                        best_label in SUPPORTED_ACCENT_LABELS
                    ),
                )
            )

        averaged_scores = {
            label: score / total_speech_seconds
            for label, score in totals.items()
        }
        ranked_scores = sorted(
            averaged_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        candidates = [
            AccentCandidate(
                rank=rank,
                label=label,
                model_score=score,
                is_supported=(
                    label in SUPPORTED_ACCENT_LABELS
                ),
            )
            for rank, (label, score) in enumerate(
                ranked_scores,
                start=1,
            )
        ]

        score_margin = (
            ranked_scores[0][1] - ranked_scores[1][1]
            if len(ranked_scores) > 1
            else None
        )
        warnings: list[WarningDetail] = []
        top_label = ranked_scores[0][0]
        top_is_unknown = (
            top_label.casefold() == "unknown"
            or top_label not in SUPPORTED_ACCENT_LABELS
        )

        if top_is_unknown:
            decision = ClassificationDecision.UNKNOWN
            predicted_accent = "unknown"
            warnings.append(
                WarningDetail(
                    code="UNKNOWN_ACCENT_LABEL",
                    message=(
                        "The model's top label is outside the supported "
                        "accent taxonomy; no accent was assigned."
                    ),
                    agent=AgentName.ACCENT_CLASSIFICATION,
                    details={
                        "model_label": top_label,
                    },
                )
            )
        elif (
            score_margin is not None
            and score_margin <= self.close_score_margin
        ):
            decision = ClassificationDecision.AMBIGUOUS
            predicted_accent = None
            warnings.append(
                WarningDetail(
                    code="CLOSE_TOP_TWO_MODEL_SCORES",
                    message=(
                        "The top two raw model scores are close; "
                        "no single accent was assigned."
                    ),
                    agent=AgentName.ACCENT_CLASSIFICATION,
                    details={
                        "top_score_margin": round(
                            score_margin,
                            6,
                        ),
                        "ambiguity_margin": self.close_score_margin,
                    },
                )
            )
        else:
            decision = ClassificationDecision.CLASSIFIED
            predicted_accent = top_label

        if len(chunk_labels) > 1:
            warnings.append(
                WarningDetail(
                    code="CHUNK_LABEL_DISAGREEMENT",
                    message=(
                        "Speech chunks produced different top accent labels; "
                        "the aggregate scores include this disagreement."
                    ),
                    agent=AgentName.ACCENT_CLASSIFICATION,
                    details={
                        "chunk_top_labels": [
                            prediction.label
                            for prediction in chunk_predictions
                        ],
                    },
                )
            )

        if top_is_unknown:
            decision = ClassificationDecision.UNKNOWN
            predicted_accent = "unknown"

        status = (
            AgentStatus.SUCCESS_WITH_WARNINGS
            if warnings
            else AgentStatus.SUCCESS
        )
        return AccentClassificationResult(
            job_id=job_id,
            status=status,
            decision=decision,
            predicted_accent=predicted_accent,
            model_name=scores.model_name,
            supported_taxonomy=list(
                SUPPORTED_ACCENT_LABELS
            ),
            ranked_candidates=candidates,
            chunk_predictions=chunk_predictions,
            top_score_margin=(
                round(score_margin, 6)
                if score_margin is not None
                else None
            ),
            warnings=warnings,
            next_agent=AgentName.VALIDATION,
            can_continue=True,
            processing_time_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),
        )

    @staticmethod
    def _insufficient(
        job_id: UUID,
        *,
        code: str,
        message: str,
        started_at: float,
    ) -> AccentClassificationResult:
        return AccentClassificationResult(
            job_id=job_id,
            status=AgentStatus.INSUFFICIENT_EVIDENCE,
            decision=ClassificationDecision.UNAVAILABLE,
            warnings=[
                WarningDetail(
                    code=code,
                    message=message,
                    agent=AgentName.ACCENT_CLASSIFICATION,
                )
            ],
            processing_time_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),
        )

    @staticmethod
    def _failed(
        *,
        job_id: UUID,
        code: str,
        message: str,
        started_at: float,
        error: Exception | None = None,
        recoverable: bool = False,
    ) -> AccentClassificationResult:
        details = (
            {"exception_type": type(error).__name__}
            if error is not None
            else {}
        )
        return AccentClassificationResult(
            job_id=job_id,
            status=AgentStatus.FAILED,
            decision=ClassificationDecision.UNAVAILABLE,
            errors=[
                ErrorDetail(
                    code=code,
                    message=message,
                    severity=Severity.ERROR,
                    agent=AgentName.ACCENT_CLASSIFICATION,
                    recoverable=recoverable,
                    details=details,
                )
            ],
            processing_time_seconds=round(
                time.perf_counter() - started_at,
                4,
            ),
        )