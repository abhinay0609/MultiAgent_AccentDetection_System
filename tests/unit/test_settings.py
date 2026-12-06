from pathlib import Path

from src.config.settings import Settings


def test_default_settings_are_valid() -> None:
    settings = Settings(
        _env_file=None,
    )

    assert settings.audio_sample_rate == 16_000
    assert settings.audio_channels == 1
    assert settings.audio_sample_width_bits == 16
    assert settings.max_file_size_mb == 250
    assert settings.max_media_duration_seconds == 600
    assert settings.min_usable_speech_seconds == 10.0
    assert settings.log_level == "INFO"
    assert settings.enable_public_urls is True
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.enable_gemini_linguistic_analysis is True

    assert ".wav" in settings.supported_input_formats
    assert ".mp3" in settings.supported_input_formats
    assert ".mp4" in settings.supported_input_formats


def test_environment_values_override_defaults(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "MAX_FILE_SIZE_MB",
        "75",
    )
    monkeypatch.setenv(
        "LOG_LEVEL",
        "debug",
    )
    monkeypatch.setenv(
        "ENABLE_PUBLIC_URLS",
        "false",
    )
    monkeypatch.setenv(
        "MIN_USABLE_SPEECH_SECONDS",
        "15.5",
    )
    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "test-api-key",
    )
    monkeypatch.setenv(
        "GEMINI_MODEL",
        "gemini-test",
    )
    monkeypatch.setenv(
        "ENABLE_GEMINI_LINGUISTIC_ANALYSIS",
        "false",
    )

    settings = Settings(
        _env_file=None,
    )

    assert settings.max_file_size_mb == 75
    assert settings.log_level == "DEBUG"
    assert settings.enable_public_urls is False
    assert settings.min_usable_speech_seconds == 15.5
    assert settings.gemini_api_key == "test-api-key"
    assert settings.gemini_model == "gemini-test"
    assert settings.enable_gemini_linguistic_analysis is False


def test_runtime_directories_are_created(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
    )

    settings.ensure_runtime_directories()

    assert settings.jobs_directory.is_dir()
    assert settings.reports_directory.is_dir()
    assert settings.logs_directory.is_dir()