"""Deterministic report construction from validated agent outputs."""

from src.schemas.classification import AccentClassificationResult
from src.schemas.common import AgentName, AgentStatus, WarningDetail
from src.schemas.evidence import SpeechEvidenceResult
from src.schemas.report import (
    RESPONSIBLE_USE_TEXT,
    ReportAlternative,
    ReportResult,
)
from src.schemas.validation import ValidationDecision, ValidationResult


class ReportService:
    """Render a report without creating or changing evidence."""

    def create_report(
        self,
        validation_result: ValidationResult,
        classification_result: AccentClassificationResult,
        evidence_result: SpeechEvidenceResult,
    ) -> ReportResult:
        job_ids = {
            validation_result.job_id,
            classification_result.job_id,
            evidence_result.job_id,
        }
        if len(job_ids) != 1:
            raise ValueError(
                "Validation, classification, and evidence results "
                "must belong to the same job."
            )

        validated_accent = validation_result.predicted_accent
        alternatives = [
            ReportAlternative(
                rank=candidate.rank,
                label=candidate.label,
                raw_model_score=candidate.model_score,
            )
            for candidate in classification_result.ranked_candidates
            if candidate.is_supported and candidate.label != validated_accent
        ][:3]

        evidence_references = list(
            dict.fromkeys(
                item.evidence_id
                for item in evidence_result.evidence_items
            )
        )
        limitations: list[str] = []
        if evidence_result.evidence_quality is not None:
            limitations.extend(
                evidence_result.evidence_quality.limitations
            )
        if evidence_result.linguistic_evidence is not None:
            limitations.extend(
                evidence_result.linguistic_evidence.limitations
            )
        limitations.extend(
            [
                (
                    "Classifier scores are raw cosine similarities, "
                    "not calibrated probabilities."
                ),
                (
                    "Only evidence references produced by the upstream "
                    "evidence agent are listed; this report does not add "
                    "new evidence."
                ),
            ]
        )
        limitations = list(dict.fromkeys(limitations))

        warnings = list(validation_result.warnings)
        if (
            validation_result.decision
            not in {
                ValidationDecision.ACCEPT,
                ValidationDecision.ACCEPT_WITH_WARNING,
            }
            and not warnings
        ):
            warnings.append(
                WarningDetail(
                    code="REPORT_NON_ACCEPTED_VALIDATION",
                    message=validation_result.reasons[0].message,
                    agent=AgentName.REPORTING,
                )
            )

        readable_report = self._render_text(
            validation_result=validation_result,
            alternatives=alternatives,
            evidence_references=evidence_references,
            limitations=limitations,
        )
        return ReportResult(
            job_id=validation_result.job_id,
            status=(
                AgentStatus.SUCCESS_WITH_WARNINGS
                if warnings
                else AgentStatus.SUCCESS
            ),
            validation_decision=validation_result.decision,
            validated_accent=validated_accent,
            alternatives=alternatives,
            evidence_references=evidence_references,
            limitations=limitations,
            responsible_use=RESPONSIBLE_USE_TEXT,
            readable_report=readable_report,
            warnings=warnings,
        )

    @staticmethod
    def _render_text(
        *,
        validation_result: ValidationResult,
        alternatives: list[ReportAlternative],
        evidence_references: list[str],
        limitations: list[str],
    ) -> str:
        lines = [
            "Accent Analysis Report",
            "======================",
            f"Validation decision: {validation_result.decision.value}",
        ]
        if validation_result.predicted_accent is None:
            lines.append("Validated accent: No accent label was assigned.")
        else:
            lines.append(
                "Validated accent: "
                f"{validation_result.predicted_accent}"
            )

        if alternatives:
            lines.extend(
                [
                    "",
                    (
                        "Other supported model candidates "
                        "(raw scores, not probabilities):"
                    ),
                ]
            )
            lines.extend(
                (
                    f"- {alternative.label}: "
                    f"{alternative.raw_model_score:.4f}"
                )
                for alternative in alternatives
            )
        else:
            lines.extend(["", "Other supported model candidates: None."])

        lines.extend(["", "Limitations:"])
        lines.extend(f"- {limitation}" for limitation in limitations)
        lines.extend(
            [
                "",
                "Evidence references: "
                + (
                    ", ".join(evidence_references)
                    if evidence_references
                    else "None available."
                ),
                "",
                "Responsible use: " + RESPONSIBLE_USE_TEXT,
            ]
        )
        return "\n".join(lines)