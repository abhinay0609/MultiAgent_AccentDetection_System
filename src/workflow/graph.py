"""LangGraph construction for the complete accent analysis workflow."""

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from src.agents.accent_classification_agent import AccentClassificationAgent
from src.agents.media_processing_agent import MediaProcessingAgent
from src.agents.reporting_agent import ReportingAgent
from src.agents.speech_evidence_agent import SpeechEvidenceAgent
from src.agents.transcription_agent import TranscriptionAgent
from src.agents.validation_agent import ValidationAgent
from src.config.settings import Settings, get_settings
from src.schemas.state import AccentAnalysisState
from src.services.acoustic_evidence_service import AcousticEvidenceService
from src.services.classifier_service import AccentClassifierService
from src.services.ffmpeg_service import FFmpegService
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
)
from src.services.llm_service import LLMService
from src.services.report_service import ReportService
from src.services.transcription_service import (
    TranscriptionService,
    TranscriptionServiceConfiguration,
)
from src.services.vad_service import VADService
from src.services.validation_service import ValidationService
from src.workflow.nodes import WorkflowAgents, WorkflowNodes
from src.workflow.routing import (
    MAX_REANALYSIS_RETRIES,
    route_after_validation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WHISPER_MODEL_PATH = PROJECT_ROOT / "models" / "faster-whisper-small"


def build_workflow(
    *,
    settings: Settings | None = None,
    agents: WorkflowAgents | None = None,
):
    """Build and compile the six-agent graph with at most one retry."""

    settings = settings or get_settings()
    retry_limit = min(
        settings.max_reanalysis_retries,
        MAX_REANALYSIS_RETRIES,
    )
    if agents is None:
        llm_service = LLMService(settings=settings)
        agents = WorkflowAgents(
            media=MediaProcessingAgent(
                settings=settings,
                ffmpeg_service=FFmpegService(settings=settings),
                vad_service=VADService(settings=settings),
            ),
            transcription=TranscriptionAgent(
                settings=settings,
                transcription_service=TranscriptionService(
                    settings=settings,
                    configuration=TranscriptionServiceConfiguration(
                        model_name="small",
                        device="cpu",
                        compute_type="int8",
                        expected_language="en",
                        beam_size=5,
                        vad_filter=False,
                    ),
                    model_path=WHISPER_MODEL_PATH,
                ),
            ),
            evidence=SpeechEvidenceAgent(
                acoustic_service=AcousticEvidenceService(),
                linguistic_service=LinguisticEvidenceService(
                    settings=settings,
                    llm_service=llm_service,
                ),
            ),
            classification=AccentClassificationAgent(
                classifier_service=AccentClassifierService()
            ),
            validation=ValidationAgent(
                settings=settings,
                validation_service=ValidationService(
                    max_reanalysis_retries=retry_limit
                ),
                llm_service=llm_service,
            ),
            reporting=ReportingAgent(
                settings=settings,
                report_service=ReportService(),
                llm_service=llm_service,
            ),
        )

    nodes = WorkflowNodes(agents)
    graph = StateGraph(AccentAnalysisState)
    graph.add_node("media", nodes.media)
    graph.add_node("transcription", nodes.transcription)
    graph.add_node("evidence", nodes.evidence)
    graph.add_node("classification", nodes.classification)
    graph.add_node("validation", nodes.validation)
    graph.add_node("schedule_reanalysis", nodes.schedule_reanalysis)
    graph.add_node("reporting", nodes.reporting)

    graph.add_edge(START, "media")
    graph.add_edge("media", "transcription")
    graph.add_edge("transcription", "evidence")
    graph.add_edge("evidence", "classification")
    graph.add_edge("classification", "validation")
    graph.add_conditional_edges(
        "validation",
        lambda state: route_after_validation(
            state,
            max_retries=retry_limit,
        ),
        {
            "retry": "schedule_reanalysis",
            "report": "reporting",
        },
    )
    graph.add_edge("schedule_reanalysis", "media")
    graph.add_edge("reporting", END)
    return graph.compile()