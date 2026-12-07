"""Download audio from supported public media URLs."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from src.config.constants import SupportedURLType
from src.config.settings import Settings, get_settings
from src.utils.files import (
    classify_public_url,
    validate_public_url,
)

SUPPORTED_COOKIE_BROWSERS = (
    "brave",
    "chrome",
    "chromium",
    "edge",
    "firefox",
    "opera",
    "safari",
    "vivaldi",
    "whale",
)


class PublicURLDownloadError(RuntimeError):
    """Raised when a public media URL cannot be downloaded."""


class UnsupportedPublicURLTypeError(
    PublicURLDownloadError
):
    """Raised when a public URL type has no downloader."""


@dataclass(frozen=True, slots=True)
class PublicURLDownloadResult:
    """Downloaded audio and available source metadata."""

    audio_path: Path
    title: str | None
    uploader: str | None


class PublicURLDownloadService:
    """Download a single YouTube video's audio as an MP3."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        cookies_from_browser: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if (
            cookies_from_browser is not None
            and cookies_from_browser
            not in SUPPORTED_COOKIE_BROWSERS
        ):
            raise ValueError(
                "Unsupported browser for YouTube cookies."
            )
        self.cookies_from_browser = (
            cookies_from_browser
        )

    def download(
        self,
        url: str,
        download_directory: str | Path,
    ) -> PublicURLDownloadResult:
        """Validate and download one supported public URL."""

        validated_url = validate_public_url(
            url,
            resolve_dns=True,
        )
        url_type = classify_public_url(
            validated_url
        )

        if url_type != SupportedURLType.YOUTUBE:
            raise UnsupportedPublicURLTypeError(
                "Only YouTube URLs can currently be downloaded."
            )

        output_directory = Path(
            download_directory
        ).resolve()
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_template = (
            output_directory
            / "youtube_audio.%(ext)s"
        )
        audio_path = output_directory / "youtube_audio.mp3"

        options: dict[str, Any] = {
            "format": "bestaudio",
            "outtmpl": str(output_template),
            "noplaylist": True,
            "max_filesize": self.settings.max_file_size_bytes,
            "match_filter": self._match_video_limits,
            "socket_timeout": (
                self.settings.url_request_timeout_seconds
            ),
            "progress_hooks": [
                self._enforce_download_size
            ],
            "retries": 1,
            "fragment_retries": 1,
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
        }
        if sys.platform == "win32":
            # Use Windows' trusted roots, including managed proxy certificates.
            options["compat_opts"] = ["no-certifi"]
        if self.cookies_from_browser:
            options["cookiesfrombrowser"] = (
                self.cookies_from_browser,
            )

        try:
            with YoutubeDL(options) as downloader:
                info = downloader.extract_info(
                    validated_url,
                    download=True,
                )
        except DownloadError as error:
            error_text = str(error).casefold()
            if (
                "sign in to confirm" in error_text
                or "not a bot" in error_text
            ):
                if self.cookies_from_browser is None:
                    message = (
                        "YouTube requires a signed-in browser session "
                        "for this video. Rerun with "
                        "--cookies-from-browser chrome, edge, or firefox "
                        "after signing into YouTube."
                    )
                else:
                    message = (
                        "YouTube rejected cookies from the selected "
                        "browser. Confirm the browser profile is signed "
                        "in to an account that can access this video."
                    )
            else:
                message = (
                    "YouTube download failed: "
                    f"{error}"
                )
            raise PublicURLDownloadError(
                message
            ) from error

        if not audio_path.is_file():
            raise PublicURLDownloadError(
                "YouTube did not produce the expected audio file."
            )

        file_size = audio_path.stat().st_size
        if file_size <= 0:
            raise PublicURLDownloadError(
                "The downloaded audio file is empty."
            )
        if file_size > self.settings.max_file_size_bytes:
            raise PublicURLDownloadError(
                "The downloaded audio exceeds the configured file-size limit."
            )

        if not isinstance(info, dict):
            raise PublicURLDownloadError(
                "YouTube returned invalid media metadata."
            )

        title = info.get("title")
        uploader = info.get("uploader")

        return PublicURLDownloadResult(
            audio_path=audio_path,
            title=title if isinstance(title, str) else None,
            uploader=(
                uploader
                if isinstance(uploader, str)
                else None
            ),
        )

    def _match_video_limits(
        self,
        info: dict[str, Any],
        *,
        incomplete: bool = False,
    ) -> str | None:
        del incomplete
        duration = info.get("duration")
        if (
            isinstance(duration, (int, float))
            and duration > self.settings.max_media_duration_seconds
        ):
            return (
                "Video exceeds the configured maximum duration."
            )

        return None

    def _enforce_download_size(
        self,
        status: dict[str, Any],
    ) -> None:
        downloaded_bytes = status.get(
            "downloaded_bytes",
            0,
        )
        if (
            isinstance(downloaded_bytes, (int, float))
            and downloaded_bytes
            > self.settings.max_file_size_bytes
        ):
            raise DownloadError(
                "Download exceeded the configured file-size limit."
            )
