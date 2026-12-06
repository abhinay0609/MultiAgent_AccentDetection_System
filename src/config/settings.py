from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.config.constants import (
    DEFAULT_AUDIO_CHANNELS,
    DEFAULT_AUDIO_SAMPLE_RATE,
    DEFAULT_AUDIO_SAMPLE_WIDTH_BITS,
    DEFAULT_JOBS_DIRECTORY,
    DEFAULT_LOG_LEVEL,
    DEFAULT_LOGS_DIRECTORY,
    DEFAULT_MAX_FILE_SIZE_MB,
    DEFAULT_MAX_MEDIA_DURATION_SECONDS,
    DEFAULT_MAX_REANALYSIS_RETRIES,
    DEFAULT_MAX_URL_REDIRECTS,
    DEFAULT_MIN_USABLE_SPEECH_SECONDS,
    DEFAULT_REPORTS_DIRECTORY,
    DEFAULT_URL_REQUEST_TIMEOUT_SECONDS,
    STANDARD_AUDIO_CODEC,
    STANDARD_AUDIO_FORMAT,
    SUPPORTED_INPUT_FORMATS,
    VALID_LOG_LEVELS,
)

# Project root:
# accent-detection-system/
# ├── .env
# └── src/
#     └── config/
#         └── settings.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application configuration loaded from defaults and environment."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -----------------------------------------------------
    # Application settings
    # -----------------------------------------------------

    app_name: str = "Multi-Agent Accent Detection System"

    app_env: str = "development"

    log_level: str = DEFAULT_LOG_LEVEL

    # -----------------------------------------------------
    # Runtime directories
    # -----------------------------------------------------

    jobs_directory: Path = Path(
        DEFAULT_JOBS_DIRECTORY
    )

    reports_directory: Path = Path(
        DEFAULT_REPORTS_DIRECTORY
    )

    logs_directory: Path = Path(
        DEFAULT_LOGS_DIRECTORY
    )

    # -----------------------------------------------------
    # Media-processing limits
    # -----------------------------------------------------

    max_file_size_mb: int = Field(
        default=DEFAULT_MAX_FILE_SIZE_MB,
        gt=0,
        le=2_000,
    )

    max_media_duration_seconds: int = Field(
        default=DEFAULT_MAX_MEDIA_DURATION_SECONDS,
        gt=0,
        le=7_200,
    )

    min_usable_speech_seconds: float = Field(
        default=DEFAULT_MIN_USABLE_SPEECH_SECONDS,
        gt=0,
    )

    # -----------------------------------------------------
    # Standard internal audio format
    # -----------------------------------------------------

    audio_sample_rate: int = Field(
        default=DEFAULT_AUDIO_SAMPLE_RATE,
        gt=0,
    )

    audio_channels: int = Field(
        default=DEFAULT_AUDIO_CHANNELS,
        ge=1,
        le=2,
    )

    audio_sample_width_bits: int = Field(
        default=DEFAULT_AUDIO_SAMPLE_WIDTH_BITS,
    )

    audio_format: str = STANDARD_AUDIO_FORMAT

    audio_codec: str = STANDARD_AUDIO_CODEC

    # -----------------------------------------------------
    # Public-URL settings
    # -----------------------------------------------------

    enable_public_urls: bool = True

    url_request_timeout_seconds: int = Field(
        default=DEFAULT_URL_REQUEST_TIMEOUT_SECONDS,
        gt=0,
        le=300,
    )

    max_url_redirects: int = Field(
        default=DEFAULT_MAX_URL_REDIRECTS,
        ge=0,
        le=10,
    )

    # -----------------------------------------------------
    # Workflow settings
    # -----------------------------------------------------

    max_reanalysis_retries: int = Field(
        default=DEFAULT_MAX_REANALYSIS_RETRIES,
        ge=0,
        le=5,
    )

    # -----------------------------------------------------
    # Gemini linguistic analysis
    # -----------------------------------------------------

    gemini_api_key: str | None = None

    gemini_model: str = "gemini-2.5-flash"

    enable_gemini_linguistic_analysis: bool = True

    # -----------------------------------------------------
    # Field validation
    # -----------------------------------------------------

    @field_validator("app_name")
    @classmethod
    def validate_app_name(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "app_name cannot be empty."
            )

        return normalized

    @field_validator("app_env")
    @classmethod
    def validate_app_environment(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().lower()

        valid_environments = {
            "development",
            "testing",
            "production",
        }

        if normalized not in valid_environments:
            raise ValueError(
                "app_env must be one of: "
                "development, testing, production."
            )

        return normalized

    @field_validator("log_level")
    @classmethod
    def validate_log_level(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().upper()

        if normalized not in VALID_LOG_LEVELS:
            raise ValueError(
                "log_level must be one of: "
                + ", ".join(
                    sorted(VALID_LOG_LEVELS)
                )
            )

        return normalized

    @field_validator("audio_sample_width_bits")
    @classmethod
    def validate_audio_sample_width(
        cls,
        value: int,
    ) -> int:
        supported_widths = {
            8,
            16,
            24,
            32,
        }

        if value not in supported_widths:
            raise ValueError(
                "audio_sample_width_bits must be "
                "8, 16, 24, or 32."
            )

        return value

    @field_validator("audio_format")
    @classmethod
    def validate_audio_format(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
            .lstrip(".")
        )

        if normalized != STANDARD_AUDIO_FORMAT:
            raise ValueError(
                "The standard internal audio format "
                f"must be '{STANDARD_AUDIO_FORMAT}'."
            )

        return normalized

    @field_validator("audio_codec")
    @classmethod
    def validate_audio_codec(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().lower()

        if normalized != STANDARD_AUDIO_CODEC:
            raise ValueError(
                "The standard internal audio codec "
                f"must be '{STANDARD_AUDIO_CODEC}'."
            )

        return normalized

    @field_validator(
        "jobs_directory",
        "reports_directory",
        "logs_directory",
        mode="after",
    )
    @classmethod
    def resolve_runtime_directory(
        cls,
        value: Path,
    ) -> Path:
        expanded_path = value.expanduser()

        if expanded_path.is_absolute():
            return expanded_path.resolve()

        return (
            PROJECT_ROOT
            / expanded_path
        ).resolve()

    @model_validator(mode="after")
    def validate_duration_thresholds(
        self,
    ) -> "Settings":
        if (
            self.min_usable_speech_seconds
            > self.max_media_duration_seconds
        ):
            raise ValueError(
                "min_usable_speech_seconds cannot be "
                "greater than "
                "max_media_duration_seconds."
            )

        return self

    # -----------------------------------------------------
    # Derived settings
    # -----------------------------------------------------

    @property
    def supported_input_formats(
        self,
    ) -> frozenset[str]:
        """Supported local input-file extensions."""

        return SUPPORTED_INPUT_FORMATS

    @property
    def max_file_size_bytes(
        self,
    ) -> int:
        """Maximum upload size converted from MB to bytes."""

        return (
            self.max_file_size_mb
            * 1024
            * 1024
        )

    @property
    def standard_audio_description(
        self,
    ) -> str:
        """Human-readable standard audio configuration."""

        return (
            f"{self.audio_format.upper()}, "
            f"{self.audio_sample_rate} Hz, "
            f"{self.audio_channels} channel(s), "
            f"{self.audio_sample_width_bits}-bit, "
            f"{self.audio_codec}"
        )

    # -----------------------------------------------------
    # Runtime initialization
    # -----------------------------------------------------

    def ensure_runtime_directories(
        self,
    ) -> None:
        """Create required runtime directories if missing."""

        runtime_directories = (
            self.jobs_directory,
            self.reports_directory,
            self.logs_directory,
        )

        for directory in runtime_directories:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            if not directory.is_dir():
                raise RuntimeError(
                    "Unable to create runtime directory: "
                    f"{directory}"
                )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return one cached settings instance for the application.

    Environment variables and the project .env file are read when this
    function is called for the first time.
    """

    settings = Settings()

    settings.ensure_runtime_directories()

    return settings


def clear_settings_cache() -> None:
    """
    Clear cached settings.

    This is mainly used by tests that modify environment variables.
    """

    get_settings.cache_clear()