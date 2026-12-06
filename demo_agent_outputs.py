"""Print the outputs of Agents 1-3 for Harvard.wav and an optional URL.

Run from the project directory:
    python demo_agent_outputs.py
    python demo_agent_outputs.py --url "https://example.com/audio.wav"
    python demo_agent_outputs.py --url "https://youtu.be/..." --cookies-from-browser edge
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from src.agents.media_processing_agent import (
    MediaProcessingAgent,
)
from src.agents.speech_evidence_agent import (
    SpeechEvidenceAgent,
)
from src.agents.transcription_agent import (
    TranscriptionAgent,
)
from src.config.constants import InputSourceType
from src.config.settings import Settings
from src.schemas.media import MediaProcessingRequest
from src.services.acoustic_evidence_service import (
    AcousticEvidenceService,
)
from src.services.ffmpeg_service import (
    FFmpegService,
)
from src.services.linguistic_evidence_service import (
    LinguisticEvidenceService,
)
from src.services.public_url_download_service import (
    SUPPORTED_COOKIE_BROWSERS,
    PublicURLDownloadService,
)
from src.services.transcription_service import (
    TranscriptionService,
    TranscriptionServiceConfiguration,
)
from src.services.vad_service import VADService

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

    if not media_result.can_continue:
        print(
            "\nDownstream processing was blocked by Agent 1. "
            "Agent 2 and Agent 3 outputs above show that stop."
        )
    elif not transcription_result.can_continue:
        print(
            "\nAgent 3 could not analyze evidence because "
            "Agent 2 did not approve continued processing."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Agents 1-3 for harvard.wav and optionally "
            "display the result for a public URL."
        )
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
            "Opt in to sending transcript text to the configured "
            "Google Gemini API for Agent 3 linguistic analysis."
        ),
    )
    arguments = parser.parse_args()
    if arguments.cookies_from_browser and not arguments.url:
        parser.error(
            "--cookies-from-browser requires --url."
        )

    if not HARVARD_AUDIO_PATH.is_file():
        raise FileNotFoundError(
            f"Harvard sample audio was not found: {HARVARD_AUDIO_PATH}"
        )
    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Local faster-whisper model was not found: {MODEL_PATH}"
        )

    settings = Settings(
        enable_gemini_linguistic_analysis=arguments.use_gemini
    )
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
            settings=settings
        ),
        minimum_usable_seconds=5.0,
        minimum_clean_chunks=1,
        minimum_words=3,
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
        )


if __name__ == "__main__":
    main()
