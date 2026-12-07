"""Schemas for Agent 4: Accent Classification."""

from enum import StrEnum
from itertools import pairwise
from typing import Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from src.schemas.common import (
    AgentName,
    AgentStatus,
    ErrorDetail,
    WarningDetail,
)

ACCENT_MODEL_NAME = "Jzuluaga/accent-id-commonaccent_ecapa"

SUPPORTED_ACCENT_LABELS = (
    "england",
    "us",
    "canada",
    "australia",
    "indian",
    "scotland",
    "ireland",
    "african",
    "malaysia",
    "newzealand",
    "southatlandtic",
    "bermuda",
    "philippines",
    "hongkong",
    "wales",
    "singapore",
)


class ClassificationDecision(StrEnum):
    CLASSIFIED = "classified"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"
    UNAVAILABLE = "unavailable"


class AccentCandidate(BaseModel):
    """One ranked accent label and its uncalibrated model score."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    rank: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=100)
    model_score: float = Field(
        allow_inf_nan=False,
        description=(
            "Raw cosine-similarity model score, not a probability "
            "or calibrated confidence."
        ),
    )
    is_supported: bool


class AccentChunkPrediction(BaseModel):
    """Top raw model score for one speech chunk."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    chunk_index: int = Field(ge=1)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    label: str = Field(min_length=1, max_length=100)
    model_score: float = Field(allow_inf_nan=False)
    is_supported: bool

    @model_validator(mode="after")
    def validate_times(self) -> Self:
        if self.end_seconds <= self.start_seconds:
            raise ValueError(
                "end_seconds must be greater than start_seconds."
            )
        return self


class AccentClassificationResult(BaseModel):
    """Final structured output produced by Agent 4."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    job_id: UUID
    agent_name: AgentName = AgentName.ACCENT_CLASSIFICATION
    status: AgentStatus
    decision: ClassificationDecision
    predicted_accent: str | None = None
    model_name: str = ACCENT_MODEL_NAME
    score_type: Literal["cosine_similarity"] = Field(
        default="cosine_similarity",
        description=(
            "Raw classifier scores. They are not calibrated probabilities "
            "or confidence values."
        ),
    )
    supported_taxonomy: list[str] = Field(
        default_factory=list,
    )
    ranked_candidates: list[AccentCandidate] = Field(
        default_factory=list,
    )
    chunk_predictions: list[AccentChunkPrediction] = Field(
        default_factory=list,
    )
    top_score_margin: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Difference between the two highest aggregated model scores; "
            "not a calibrated confidence margin."
        ),
    )
    warnings: list[WarningDetail] = Field(
        default_factory=list,
    )
    errors: list[ErrorDetail] = Field(
        default_factory=list,
    )
    next_agent: AgentName | None = None
    can_continue: bool = False
    processing_time_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        successful = {
            AgentStatus.SUCCESS,
            AgentStatus.SUCCESS_WITH_WARNINGS,
        }

        if self.status in successful:
            if not self.ranked_candidates:
                raise ValueError(
                    "Successful classification requires ranked candidates."
                )
            if not self.chunk_predictions:
                raise ValueError(
                    "Successful classification requires chunk predictions."
                )
            if not self.supported_taxonomy:
                raise ValueError(
                    "Successful classification requires a supported taxonomy."
                )
            if not self.can_continue:
                raise ValueError(
                    "Successful classification must continue."
                )
            if self.next_agent != AgentName.VALIDATION:
                raise ValueError(
                    "Successful Agent 4 output must route to Agent 5."
                )
            if self.errors:
                raise ValueError(
                    "Successful classification cannot contain errors."
                )

            expected_ranks = list(
                range(1, len(self.ranked_candidates) + 1)
            )
            actual_ranks = [
                candidate.rank
                for candidate in self.ranked_candidates
            ]
            if actual_ranks != expected_ranks:
                raise ValueError(
                    "Candidate ranks must be contiguous and start at one."
                )

            scores = [
                candidate.model_score
                for candidate in self.ranked_candidates
            ]
            if any(
                earlier < later
                for earlier, later in pairwise(scores)
            ):
                raise ValueError(
                    "Candidates must be ranked by descending model score."
                )

            taxonomy = set(self.supported_taxonomy)
            if len(taxonomy) != len(self.supported_taxonomy):
                raise ValueError(
                    "Supported taxonomy labels must be unique."
                )
            if any(
                candidate.is_supported
                != (candidate.label in taxonomy)
                for candidate in self.ranked_candidates
            ):
                raise ValueError(
                    "Candidate support flags must match the taxonomy."
                )
            if any(
                prediction.is_supported
                != (prediction.label in taxonomy)
                for prediction in self.chunk_predictions
            ):
                raise ValueError(
                    "Chunk support flags must match the taxonomy."
                )

            top_candidate = self.ranked_candidates[0]
            if self.decision == ClassificationDecision.CLASSIFIED:
                if (
                    self.predicted_accent != top_candidate.label
                    or not top_candidate.is_supported
                ):
                    raise ValueError(
                        "A classified prediction must be the supported "
                        "top-ranked candidate."
                    )
            elif self.decision == ClassificationDecision.AMBIGUOUS:
                if self.predicted_accent is not None or not self.warnings:
                    raise ValueError(
                        "Ambiguous classification requires warnings and "
                        "cannot assign a label."
                    )
            elif self.decision == ClassificationDecision.UNKNOWN:
                if (
                    self.predicted_accent != "unknown"
                    or top_candidate.is_supported
                ):
                    raise ValueError(
                        "Unknown classification must use the 'unknown' label "
                        "for an unsupported top candidate."
                    )
            else:
                raise ValueError(
                    "Successful classification cannot be unavailable."
                )

        if (
            self.status == AgentStatus.SUCCESS_WITH_WARNINGS
            and not self.warnings
        ):
            raise ValueError(
                "SUCCESS_WITH_WARNINGS requires at least one warning."
            )

        if self.status in {
            AgentStatus.INSUFFICIENT_EVIDENCE,
            AgentStatus.UNSUPPORTED_INPUT,
            AgentStatus.FAILED,
        }:
            if self.can_continue:
                raise ValueError(
                    "Stopping classification results cannot continue."
                )
            if self.next_agent is not None:
                raise ValueError(
                    "Stopping classification results cannot specify next_agent."
                )
            if self.decision != ClassificationDecision.UNAVAILABLE:
                raise ValueError(
                    "Stopping classification results must be unavailable."
                )
            if self.predicted_accent is not None:
                raise ValueError(
                    "Stopping classification results cannot assign a label."
                )

        if self.status == AgentStatus.FAILED and not self.errors:
            raise ValueError(
                "FAILED classification requires a structured error."
            )

        return self