import sys
from pathlib import Path

import pytest
from yt_dlp.utils import DownloadError

from src.config.settings import Settings
from src.services import public_url_download_service
from src.services.public_url_download_service import (
    PublicURLDownloadError,
    PublicURLDownloadService,
    UnsupportedPublicURLTypeError,
)


def test_download_youtube_audio(
    monkeypatch,
    tmp_path: Path,
) -> None:
    options_seen: dict = {}

    class FakeYoutubeDL:
        def __init__(self, options):
            options_seen.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def extract_info(
            self,
            url,
            *,
            download,
        ):
            assert url == "https://youtu.be/example"
            assert download
            audio_path = (
                Path(options_seen["outtmpl"])
                .with_name("youtube_audio.mp3")
            )
            audio_path.write_bytes(b"mp3 bytes")
            return {
                "title": "Sample video",
                "uploader": "Sample channel",
                "duration": 12,
            }

    monkeypatch.setattr(
        public_url_download_service,
        "validate_public_url",
        lambda url, *, resolve_dns: url,
    )
    monkeypatch.setattr(
        public_url_download_service,
        "YoutubeDL",
        FakeYoutubeDL,
    )

    service = PublicURLDownloadService(
        settings=Settings(
            _env_file=None,
            max_media_duration_seconds=60,
        ),
        cookies_from_browser="edge",
    )

    result = service.download(
        "https://youtu.be/example",
        tmp_path,
    )

    assert result.audio_path.is_file()
    assert result.audio_path.read_bytes() == b"mp3 bytes"
    assert result.title == "Sample video"
    assert result.uploader == "Sample channel"
    assert options_seen["noplaylist"] is True
    assert options_seen["format"] == "bestaudio"
    assert "max_downloads" not in options_seen
    if sys.platform == "win32":
        assert options_seen["compat_opts"] == ["no-certifi"]
    assert options_seen["postprocessors"][0]["preferredcodec"] == "mp3"
    assert options_seen["cookiesfrombrowser"] == ("edge",)


def test_download_rejects_videos_over_duration_limit(
    tmp_path: Path,
) -> None:
    service = PublicURLDownloadService(
        settings=Settings(
            _env_file=None,
            max_media_duration_seconds=60,
        )
    )

    reason = service._match_video_limits(
        {"duration": 61}
    )

    assert reason == (
        "Video exceeds the configured maximum duration."
    )


def test_download_rejects_unsupported_public_url(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        public_url_download_service,
        "validate_public_url",
        lambda url, *, resolve_dns: url,
    )
    monkeypatch.setattr(
        public_url_download_service,
        "YoutubeDL",
        lambda options: pytest.fail(
            "Downloader must not run for unsupported URLs."
        ),
    )

    service = PublicURLDownloadService(
        settings=Settings(_env_file=None)
    )

    with pytest.raises(UnsupportedPublicURLTypeError):
        service.download(
            "https://example.com/recording",
            tmp_path,
        )


def test_sign_in_required_error_explains_browser_cookie_option(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class SignInRequiredYoutubeDL:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def extract_info(
            self,
            url,
            *,
            download,
        ):
            raise DownloadError(
                "Sign in to confirm you're not a bot."
            )

    monkeypatch.setattr(
        public_url_download_service,
        "validate_public_url",
        lambda url, *, resolve_dns: url,
    )
    monkeypatch.setattr(
        public_url_download_service,
        "YoutubeDL",
        SignInRequiredYoutubeDL,
    )

    service = PublicURLDownloadService(
        settings=Settings(_env_file=None)
    )

    with pytest.raises(
        PublicURLDownloadError,
        match="--cookies-from-browser",
    ):
        service.download(
            "https://youtu.be/example",
            tmp_path,
        )
