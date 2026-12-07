"""Print the outputs of Agents 1-6 for Harvard.wav and optional inputs.

Run from the project directory:
    python demo_agent_outputs.py
    python demo_agent_outputs.py --url "<actual-public-video-url>"
    python demo_agent_outputs.py --file "<existing-audio-file>" --url "<actual-public-video-url>" --use-gemini
    python demo_agent_outputs.py --url "<actual-youtube-url>" --cookies-from-browser edge
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from src.agents.accent_classification_agent import (
    AccentClassificationAgent,
)
from src.agents.media_processing_agent import (
    MediaProcessingAgent,
)
from src.agents.reporting_agent import ReportingAgent
from src.agents.speech_evidence_agent import (
    SpeechEvidenceAgent,
)
from src.agents.transcription_agent import (
    TranscriptionAgent,
)
from src.agents.validation_agent import ValidationAgent
from src.config.constants import InputSourceType
from src.config.settings import Settings
from src.schemas.media import MediaProcessingRequest
from src.services.acoustic_evidence_service import (
    AcousticEvidenceService,
)
from src.services.classifier_service import (
    DEFAULT_MODEL_DIRECTORY,
    AccentClassifierService,
)
from src.services.ffmpeg_service import (
    FFmpegService,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
)
from src.services.llm_service import LLMService
from src.services.public_url_download_service import (
    SUPPORTED_COOKIE_BROWSERS,
    PublicURLDownloadService,
)
from src.services.transcription_service import (
    TranscriptionService,
    TranscriptionServiceConfiguration,
)
from src.services.vad_service import VADService
from src.services.validation_service import ValidationService

PROJECT_ROOT = Path(__file__).resolve().parent
HARVARD_AUDIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "test_samples"
    / "harvard.wav"
)
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "faster-whisper-small"
)


def print_agent_output(
    agent_name: str,
    result: BaseModel,
) -> None:
    print(f"\n--- {agent_name} ---")
    print(
        json.dumps(
            result.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        )
    )


def run_pipeline(
    label: str,
    request: MediaProcessingRequest,
    *,
    media_agent: MediaProcessingAgent,
    transcription_agent: TranscriptionAgent,
    evidence_agent: SpeechEvidenceAgent,
    classification_agent: AccentClassificationAgent,
    validation_agent: ValidationAgent,
    reporting_agent: ReportingAgent,
) -> None:
    print(f"\n{'=' * 72}\n{label}\n{'=' * 72}")

    media_result = media_agent.process(request)
    print_agent_output(
        "Agent 1 - Media Processing",
        media_result,
    )

    transcription_result = transcription_agent.process(
        media_result
    )
    print_agent_output(
        "Agent 2 - Transcription",
        transcription_result,
    )

    evidence_result = evidence_agent.process(
        media_result,
        transcription_result,
    )
    print_agent_output(
        "Agent 3 - Speech Evidence",
        evidence_result,
    )

    classification_result = classification_agent.process(
        media_result,
        evidence_result,
    )
    print_agent_output(
        "Agent 4 - Accent Classification",
        classification_result,
    )

    validation_result = validation_agent.process(
        media_result,
        transcription_result,
        evidence_result,
        classification_result,
    )
    print_agent_output(
        "Agent 5 - Critic / Validation",
        validation_result,
    )

    report_result = reporting_agent.process(
        validation_result,
        classification_result,
        evidence_result,
    )
    print_agent_output(
        "Agent 6 - Reporting (structured JSON)",
        report_result,
    )
    print("\n--- Agent 6 - Readable report ---")
    print(report_result.readable_report)
    if report_result.llm_wording_suggestion:
        print("\n--- Agent 6 - Gemini wording suggestion (advisory) ---")
        print(report_result.llm_wording_suggestion)

    if not media_result.can_continue:
        print(
            "\nDownstream processing was blocked by Agent 1. "
            "Outputs above show that stop."
        )
    elif not transcription_result.can_continue:
        print(
            "\nAgent 3 could not analyze evidence because "
            "Agent 2 did not approve continued processing."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Agents 1-6 for harvard.wav and optional local audio "
            "and/or public URL inputs."
        )
    )
    parser.add_argument(
        "--file",
        type=Path,
        help=(
            "Also process an existing local WAV, MP3, or MP4 file "
            "in addition to the bundled Harvard sample."
        ),
    )
    parser.add_argument(
        "--url",
        help=(
            "Also process a supported public YouTube URL."
        ),
    )
    parser.add_argument(
        "--cookies-from-browser",
        choices=SUPPORTED_COOKIE_BROWSERS,
        help=(
            "Opt in to reading cookies from this local browser profile "
            "for YouTube authentication. Cookies are not read unless a "
            "URL is processed."
        ),
    )
    parser.add_argument(
        "--use-gemini",
        action="store_true",
        help=(
            "Opt in to sending transcript text and validation evidence "
            "to the configured Google Gemini API for Agent 3 and Agent 5 "
            "review, plus advisory Agent 6 wording."
        ),
    )
    arguments = parser.parse_args()
    if arguments.cookies_from_browser and not arguments.url:
        parser.error(
            "--cookies-from-browser requires --url."
        )
    if arguments.url and any(
        marker in arguments.url.casefold()
        for marker in (
            "real_video_id",
            "replace-with",
            "...",
            "<",
            ">",
        )
    ):
        parser.error(
            "--url contains an example placeholder. Paste a real, "
            "publicly accessible YouTube URL."
        )

    if arguments.file and not arguments.file.is_file():
        raise FileNotFoundError(
            f"Local audio file was not found: {arguments.file}"
        )
    if not HARVARD_AUDIO_PATH.is_file():
        raise FileNotFoundError(
            f"Harvard sample audio was not found: {HARVARD_AUDIO_PATH}"
        )
    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Local faster-whisper model was not found: {MODEL_PATH}"
        )
    if not DEFAULT_MODEL_DIRECTORY.is_dir():
        raise FileNotFoundError(
            "Local accent ECAPA model was not found: "
            f"{DEFAULT_MODEL_DIRECTORY}"
        )

    settings = Settings(
        enable_gemini_linguistic_analysis=arguments.use_gemini
    )
    llm_service = LLMService(settings=settings)
    media_agent = MediaProcessingAgent(
        settings=settings,
        ffmpeg_service=FFmpegService(settings=settings),
        vad_service=VADService(settings=settings),
        public_url_download_service=PublicURLDownloadService(
            settings=settings,
            cookies_from_browser=(
                arguments.cookies_from_browser
            ),
        ),
    )
    transcription_agent = TranscriptionAgent(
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
            model_path=MODEL_PATH,
        ),
    )
    evidence_agent = SpeechEvidenceAgent(
        acoustic_service=AcousticEvidenceService(),
        linguistic_service=LinguisticEvidenceService(
            settings=settings,
            llm_service=llm_service,
        ),
        minimum_usable_seconds=5.0,
        minimum_clean_chunks=1,
        minimum_words=3,
    )
    classification_agent = AccentClassificationAgent(
        classifier_service=AccentClassifierService()
    )
    validation_agent = ValidationAgent(
        validation_service=ValidationService(
            max_reanalysis_retries=settings.max_reanalysis_retries
        ),
        llm_service=llm_service,
        settings=settings,
    )
    reporting_agent = ReportingAgent(
        llm_service=llm_service,
        settings=settings,
    )

    run_pipeline(
        "Harvard audio",
        MediaProcessingRequest(
            source_type=InputSourceType.LOCAL_FILE,
            local_file_path=HARVARD_AUDIO_PATH,
            original_filename=HARVARD_AUDIO_PATH.name,
        ),
        media_agent=media_agent,
        transcription_agent=transcription_agent,
        evidence_agent=evidence_agent,
        classification_agent=classification_agent,
        validation_agent=validation_agent,
        reporting_agent=reporting_agent,
    )

    if arguments.file:
        run_pipeline(
            f"Local audio: {arguments.file}",
            MediaProcessingRequest(
                source_type=InputSourceType.LOCAL_FILE,
                local_file_path=arguments.file,
                original_filename=arguments.file.name,
            ),
            media_agent=media_agent,
            transcription_agent=transcription_agent,
            evidence_agent=evidence_agent,
            classification_agent=classification_agent,
            validation_agent=validation_agent,
            reporting_agent=reporting_agent,
        )

    if arguments.url:
        run_pipeline(
            f"Public URL: {arguments.url}",
            MediaProcessingRequest(
                source_type=InputSourceType.PUBLIC_URL,
                public_url=arguments.url,
            ),
            media_agent=media_agent,
            transcription_agent=transcription_agent,
            evidence_agent=evidence_agent,
            classification_agent=classification_agent,
            validation_agent=validation_agent,
            reporting_agent=reporting_agent,
        )


if __name__ == "__main__":
    main()
