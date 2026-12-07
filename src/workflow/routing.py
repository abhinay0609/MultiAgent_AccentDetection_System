"""Conditional routing for Agent 5 decisions."""

from src.schemas.state import AccentAnalysisState
from src.schemas.validation import ValidationDecision

MAX_REANALYSIS_RETRIES = 1


def route_after_validation(
    state: AccentAnalysisState,
    *,
    max_retries: int = MAX_REANALYSIS_RETRIES,
) -> str:
    """Retry the full pipeline once when Agent 5 requests reanalysis."""

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")
    if state.validation_result is None:
        raise RuntimeError(
            "Validation result is required before workflow routing."
        )
    if (
        state.validation_result.decision == ValidationDecision.REANALYZE
        and state.job.retry_count < max_retries
    ):
        return "retry"
    return "report"