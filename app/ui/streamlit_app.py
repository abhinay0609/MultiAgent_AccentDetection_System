"""Streamlit interface for the six-agent accent analysis workflow."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import streamlit as st

from src.config.constants import InputSourceType
from src.config.settings import Settings, get_settings
from src.schemas.common import JobMetadata
from src.schemas.media import MediaProcessingRequest
from src.schemas.state import AccentAnalysisState
from src.schemas.validation import ValidationDecision
from src.utils.logging import configure_logging, get_logger
from src.workflow.graph import build_workflow

SUPPORTED_UPLOAD_EXTENSIONS = ("wav", "mp3", "mp4")
LOGGER = get_logger(__name__)


@st.cache_resource
def initialize_logging(log_level: str, logs_directory: str) -> str:
    """Configure one shared JSON console/file logger for Streamlit."""

    return str(configure_logging(log_level, logs_directory))


def _process_input(
    *,
    job_id: UUID,
    enable_gemini: bool,
    progress: Any,
    filename: str | None = None,
    file_bytes: bytes | None = None,
    public_url: str | None = None,
) -> AccentAnalysisState:
    if public_url is None:
        if filename is None or file_bytes is None:
            raise ValueError(
                "Provide either a local media file or a public URL."
            )
    elif filename is not None or file_bytes is not None:
        raise ValueError(
            "Provide either a local media file or a public URL, not both."
        )

    base_settings = get_settings()
    settings = base_settings.model_copy(
        update={"enable_gemini_linguistic_analysis": enable_gemini}
    )
    log_path = initialize_logging(
        settings.log_level,
        str(settings.logs_directory),
    )
    LOGGER.info(
        "Starting media analysis workflow.",
        extra={"job_id": str(job_id), "event_name": "workflow_started"},
    )
    if enable_gemini and not settings.gemini_api_key:
        progress.write(
            "Gemini is enabled, but GEMINI_API_KEY is not configured. "
            "Agents will report LLM review as unavailable."
        )

    if public_url is not None:
        request = MediaProcessingRequest(
            job_id=job_id,
            source_type=InputSourceType.PUBLIC_URL,
            public_url=public_url,
        )
        source_type = InputSourceType.PUBLIC_URL
        source_name = public_url
        return _run_workflow(
            request=request,
            source_type=source_type,
            source_name=source_name,
            settings=settings,
            progress=progress,
            log_path=log_path,
        )

    suffix = Path(filename).suffix.casefold()
    with tempfile.TemporaryDirectory(prefix="accent-upload-") as directory:
        audio_path = Path(directory) / f"upload{suffix}"
        audio_path.write_bytes(file_bytes)
        request = MediaProcessingRequest(
            job_id=job_id,
            source_type=InputSourceType.LOCAL_FILE,
            local_file_path=audio_path,
            original_filename=Path(filename).name,
        )
        return _run_workflow(
            request=request,
            source_type=InputSourceType.LOCAL_FILE,
            source_name=Path(filename).name,
            settings=settings,
            progress=progress,
            log_path=log_path,
        )


def _run_workflow(
    *,
    request: MediaProcessingRequest,
    source_type: InputSourceType,
    source_name: str,
    settings: Settings,
    progress: Any,
    log_path: str,
) -> AccentAnalysisState:
    initial_state = AccentAnalysisState(
        job=JobMetadata(
            job_id=request.job_id,
            source_type=source_type,
            source_name=source_name,
        ),
        media_request=request,
        input_source=source_name,
        input_type=source_type.value,
    )
    workflow = build_workflow(settings=settings)
    final_values = initial_state.model_dump(mode="python")
    for update_event in workflow.stream(
        initial_state,
        stream_mode="updates",
    ):
        for node_name, node_update in update_event.items():
            final_values.update(node_update)
            progress.write(
                f"Completed {node_name.replace('_', ' ').title()}"
            )

    result = AccentAnalysisState.model_validate(final_values)
    LOGGER.info(
        "Media analysis workflow completed.",
        extra={
            "job_id": str(result.job.job_id),
            "event_name": "workflow_completed",
        },
    )
    progress.caption(f"Application log: {log_path}")
    return result


def _render_accent_scores(
    state: AccentAnalysisState,
    validated_accent: str | None,
) -> None:
    classification = state.classification_result
    candidates = (
        [
            candidate
            for candidate in classification.ranked_candidates
            if candidate.is_supported
        ]
        if classification is not None
        else []
    )
    if not candidates:
        st.info("No supported accent scores are available to display.")
        return

    st.subheader("Ranked supported accents")
    st.caption(
        "Scores are raw cosine similarities, not probabilities or calibrated "
        "confidence. Only an accent accepted by Agent 5 is a validated "
        "prediction."
    )
    st.dataframe(
        [
            {
                "Rank": candidate.rank,
                "Accent": candidate.label,
                "Raw model score": f"{candidate.model_score:.4f}",
                "Validation": (
                    "Validated prediction"
                    if candidate.label == validated_accent
                    else "Model candidate — not validated"
                ),
            }
            for candidate in candidates
        ],
        hide_index=True,
        width="stretch",
    )

    chart_data = {
        "Raw cosine similarity": {
            candidate.label: candidate.model_score
            for candidate in candidates
        }
    }
    st.markdown("#### Score comparison")
    st.bar_chart(
        chart_data,
        horizontal=True,
        sort=False,
        height=max(280, 32 * len(candidates)),
        alt=(
            "Ranked supported accent candidates by raw cosine similarity; "
            "scores are not probabilities."
        ),
    )


def _render_evidence(state: AccentAnalysisState) -> None:
    evidence = state.evidence_result
    st.subheader("Evidence")
    if evidence is None:
        st.info("Agent 3 did not produce evidence.")
        return

    quality = evidence.evidence_quality
    if quality is not None:
        quality_columns = st.columns(3)
        quality_columns[0].metric(
            "Evidence quality",
            quality.quality_label.replace("_", " ").title(),
        )
        quality_columns[1].metric(
            "Usable audio",
            "Sufficient" if quality.sufficient_audio else "Limited",
        )
        quality_columns[2].metric(
            "Transcript",
            "Sufficient" if quality.sufficient_transcript else "Limited",
        )
        st.caption(
            f"Evidence-quality indicator: {quality.quality_score:.2f}; "
            "this is not accent confidence."
        )

    if evidence.evidence_items:
        st.dataframe(
            [
                {
                    "Evidence ID": item.evidence_id,
                    "Category": item.evidence_type.value.title(),
                    "Observation": item.observation,
                    "Strength": item.strength.value.replace(
                        "_", " "
                    ).title(),
                    "Reliability": item.reliability.value.title(),
                    "Time (s)": (
                        f"{item.start_seconds:.2f}–{item.end_seconds:.2f}"
                        if (
                            item.start_seconds is not None
                            and item.end_seconds is not None
                        )
                        else "Not available"
                    ),
                    "Limitation": item.limitation or "—",
                }
                for item in evidence.evidence_items
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("Agent 3 produced no individual evidence items.")

    if evidence.linguistic_evidence is not None:
        with st.expander("Linguistic evidence summary"):
            st.write(evidence.linguistic_evidence.summary)
            for observation in evidence.linguistic_evidence.observations:
                st.markdown(
                    f"- **{observation.category}:** {observation.observation}"
                )
                if observation.quoted_text:
                    st.caption(f"Transcript excerpt: “{observation.quoted_text}”")
                if observation.limitation:
                    st.caption(f"Limitation: {observation.limitation}")
            for limitation in evidence.linguistic_evidence.limitations:
                st.markdown(f"- Limitation: {limitation}")


def _render_results(state: AccentAnalysisState) -> None:
    report = state.report_result
    if report is None:
        st.error("The workflow completed without producing a report.")
        return

    st.subheader("Validated result")
    if report.validation_decision in {
        ValidationDecision.ACCEPT,
        ValidationDecision.ACCEPT_WITH_WARNING,
    }:
        st.metric("Predicted accent", report.validated_accent)
        st.success(f"Agent 5 decision: {report.validation_decision.value}")
    else:
        st.metric("Predicted accent", "No label validated")
        st.warning(
            f"Agent 5 decision: {report.validation_decision.value}. "
            "The ranked scores below are model candidates, not validated "
            "predictions."
        )
    _render_accent_scores(state, report.validated_accent)

    st.subheader("Limitations and responsible use")
    limitations = list(report.limitations)
    if state.evidence_result is not None:
        limitations.extend(
            item.limitation
            for item in state.evidence_result.evidence_items
            if item.limitation
        )
    for limitation in dict.fromkeys(limitations):
        st.markdown(f"- {limitation}")
    st.info(report.responsible_use)

    _render_evidence(state)

    with st.expander("Full readable report"):
        st.markdown(report.readable_report)
    if report.llm_wording_suggestion:
        with st.expander("Gemini wording suggestion (advisory)"):
            st.write(report.llm_wording_suggestion)

    st.subheader("Processing results")
    agent_results = (
        ("Agent 1 — Media processing", state.media_result),
        ("Agent 2 — Transcription", state.transcription_result),
        ("Agent 3 — Speech evidence", state.evidence_result),
        ("Agent 4 — Accent classification", state.classification_result),
        ("Agent 5 — Validation", state.validation_result),
        ("Agent 6 — Reporting", report),
    )
    for title, result in agent_results:
        with st.expander(title):
            if result is None:
                st.info("This agent did not produce a result.")
            else:
                st.json(result.model_dump(mode="json"))

    report_json = report.model_dump_json(indent=2)
    safe_job_id = str(report.job_id)
    st.download_button(
        "Download structured report (JSON)",
        data=report_json,
        file_name=f"accent-report-{safe_job_id}.json",
        mime="application/json",
    )
    st.download_button(
        "Download readable report (TXT)",
        data=report.readable_report,
        file_name=f"accent-report-{safe_job_id}.txt",
        mime="text/plain",
    )
    st.caption(
        f"Job {state.job.job_id} · {state.job.status.value} · "
        f"{state.job.retry_count} reanalysis retries"
    )


def main() -> None:
    st.set_page_config(
        page_title="Accent Detection System",
        layout="wide",
    )
    st.title("English Accent Analysis")
    st.caption(
        "Upload audio or enter a public YouTube URL to run the "
        "six-agent analysis workflow. "
        "Accent estimates are not identity or nationality predictions."
    )

    settings = get_settings()
    initialize_logging(
        settings.log_level,
        str(settings.logs_directory),
    )
    input_mode = st.radio(
        "Input source",
        ("Upload a file", "Public YouTube URL"),
        horizontal=True,
    )
    uploaded_file = None
    public_url = ""
    if input_mode == "Upload a file":
        uploaded_file = st.file_uploader(
            "Choose a WAV, MP3, or MP4 file",
            type=list(SUPPORTED_UPLOAD_EXTENSIONS),
        )
    else:
        public_url = st.text_input(
            "Public YouTube URL",
            placeholder="https://youtu.be/...",
            help=(
                "Only publicly accessible YouTube videos are currently "
                "supported. Private or unavailable videos cannot be "
                "downloaded."
            ),
        )

    enable_gemini = st.checkbox(
        "Enable Gemini reviews (Agents 3 and 5, plus Agent 6 wording)",
        value=False,
        help=(
            "When enabled, transcript text and analysis evidence are sent "
            "to the configured Gemini API."
        ),
    )

    if uploaded_file is None and not public_url.strip():
        st.info("Choose a file or enter a public YouTube URL to begin.")
        return

    if uploaded_file is not None:
        st.write(
            f"Selected: `{uploaded_file.name}` "
            f"({uploaded_file.size / (1024 * 1024):.2f} MB)"
        )
        if uploaded_file.size > settings.max_file_size_bytes:
            st.error(
                "The selected file exceeds the configured limit of "
                f"{settings.max_file_size_mb} MB."
            )
            return

    if st.button("Analyze media", type="primary"):
        progress = st.status("Starting six-agent analysis...", expanded=True)
        job_id = uuid4()
        try:
            state = _process_input(
                job_id=job_id,
                enable_gemini=enable_gemini,
                progress=progress,
                filename=uploaded_file.name if uploaded_file else None,
                file_bytes=uploaded_file.getvalue() if uploaded_file else None,
                public_url=public_url.strip() if public_url.strip() else None,
            )
            progress.update(
                label="Analysis complete.",
                state="complete",
                expanded=False,
            )
            st.session_state["accent_analysis_result"] = state
        except Exception as error:
            LOGGER.exception(
                "Uploaded-audio workflow failed.",
                extra={
                    "job_id": str(job_id),
                    "event_name": "workflow_failed",
                },
            )
            progress.update(
                label="Analysis failed.",
                state="error",
                expanded=True,
            )
            st.error(f"Analysis failed: {error}")
            return

    result = st.session_state.get("accent_analysis_result")
    if isinstance(result, AccentAnalysisState):
        _render_results(result)


if __name__ == "__main__":
    main()
