"""Shared constants for the Multi-Agent Accent Detection System.

This module contains fixed application values used by configuration,
input validation, media processing, URL handling, logging, and workflow
control.

Environment-dependent values should be defined in settings.py, not here.
"""

from enum import StrEnum

# =========================================================
# Input source types
# =========================================================


class InputSourceType(StrEnum):
    """Ways media can enter the application."""

    LOCAL_FILE = "local_file"
    PUBLIC_URL = "public_url"


# =========================================================
# Supported local-file formats
# =========================================================


class SupportedInputFormat(StrEnum):
    """File extensions accepted as local inputs in Version 1."""

    WAV = ".wav"
    MP3 = ".mp3"
    MP4 = ".mp4"


SUPPORTED_INPUT_FORMATS: frozenset[str] = frozenset(
    media_format.value
    for media_format in SupportedInputFormat
)


# =========================================================
# Public URL types
# =========================================================


class SupportedURLType(StrEnum):
    """Supported categories of public media URLs."""

    YOUTUBE = "youtube"
    LOOM = "loom"
    DIRECT_MEDIA = "direct_media"
    GENERIC_PUBLIC_URL = "generic_public_url"


SUPPORTED_DIRECT_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".mp4",
        ".m4a",
        ".webm",
    }
)

SUPPORTED_URL_SCHEMES: frozenset[str] = frozenset(
    {
        "http",
        "https",
    }
)


# =========================================================
# Recognized media-platform hosts
# =========================================================


YOUTUBE_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
    }
)

LOOM_HOSTS: frozenset[str] = frozenset(
    {
        "loom.com",
        "www.loom.com",
    }
)


# =========================================================
# URL security boundaries
# =========================================================


PRIVATE_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
    }
)


# =========================================================
# Standard internal audio format
# =========================================================


STANDARD_AUDIO_FORMAT = "wav"
STANDARD_AUDIO_EXTENSION = ".wav"
STANDARD_AUDIO_CODEC = "pcm_s16le"

DEFAULT_AUDIO_SAMPLE_RATE = 16_000
DEFAULT_AUDIO_CHANNELS = 1
DEFAULT_AUDIO_SAMPLE_WIDTH_BITS = 16


# =========================================================
# Default media-processing limits
# =========================================================


DEFAULT_MAX_FILE_SIZE_MB = 250

# Ten minutes.
DEFAULT_MAX_MEDIA_DURATION_SECONDS = 600

DEFAULT_MIN_USABLE_SPEECH_SECONDS = 10.0


# =========================================================
# Default public-URL settings
# =========================================================


DEFAULT_URL_REQUEST_TIMEOUT_SECONDS = 30
DEFAULT_MAX_URL_REDIRECTS = 5


# =========================================================
# Default runtime directories
# =========================================================


DEFAULT_JOBS_DIRECTORY = "data/jobs"
DEFAULT_REPORTS_DIRECTORY = "reports"
DEFAULT_LOGS_DIRECTORY = "logs"


# =========================================================
# Workflow defaults
# =========================================================


DEFAULT_MAX_REANALYSIS_RETRIES = 1


# =========================================================
# Logging defaults
# =========================================================


DEFAULT_LOG_LEVEL = "INFO"

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }
)