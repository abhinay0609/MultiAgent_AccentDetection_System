from pathlib import Path

import pytest

from src.config.constants import (
    InputSourceType,
    SupportedURLType,
)
from src.utils.files import (
    classify_public_url,
    detect_input_source_type,
    ensure_directory,
    get_file_extension,
    is_path_within_directory,
    is_supported_input,
    sanitize_filename,
    validate_file_size,
    validate_public_url,
    validate_supported_input,
)


def test_sanitize_filename_removes_path() -> None:
    result = sanitize_filename(
        "../../unsafe recording.mp3"
    )

    assert result == "unsafe_recording.mp3"


def test_supported_extensions() -> None:
    assert is_supported_input(
        "sample.wav"
    )
    assert is_supported_input(
        "sample.MP3"
    )
    assert is_supported_input(
        "sample.mp4"
    )
    assert not is_supported_input(
        "sample.txt"
    )


def test_extension_is_normalized() -> None:
    assert (
        get_file_extension(
            "sample.MP3"
        )
        == ".mp3"
    )


def test_unsupported_extension_is_rejected() -> None:
    with pytest.raises(
        ValueError
    ):
        validate_supported_input(
            "sample.exe"
        )


def test_validate_file_size(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "sample.wav"
    test_file.write_bytes(
        b"12345"
    )

    size = validate_file_size(
        test_file,
        maximum_size_bytes=100,
    )

    assert size == 5


def test_empty_file_is_rejected(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "empty.wav"
    test_file.touch()

    with pytest.raises(
        ValueError
    ):
        validate_file_size(
            test_file,
            maximum_size_bytes=100,
        )


def test_youtube_url_classification() -> None:
    url = (
        "https://www.youtube.com/"
        "watch?v=example"
    )

    assert (
        classify_public_url(url)
        == SupportedURLType.YOUTUBE
    )


def test_loom_url_classification() -> None:
    url = (
        "https://www.loom.com/"
        "share/example"
    )

    assert (
        classify_public_url(url)
        == SupportedURLType.LOOM
    )


def test_direct_media_url_classification() -> None:
    url = (
        "https://media.example.com/"
        "sample.mp4"
    )

    assert (
        classify_public_url(url)
        == SupportedURLType.DIRECT_MEDIA
    )


def test_localhost_url_is_rejected() -> None:
    with pytest.raises(
        ValueError
    ):
        validate_public_url(
            "http://localhost/video.mp4"
        )


def test_private_ip_url_is_rejected() -> None:
    with pytest.raises(
        ValueError
    ):
        validate_public_url(
            "http://192.168.1.10/video.mp4"
        )


def test_embedded_credentials_are_rejected() -> None:
    with pytest.raises(
        ValueError
    ):
        validate_public_url(
            "https://user:password@example.com/video.mp4"
        )


def test_input_source_detection() -> None:
    assert (
        detect_input_source_type(
            "sample.mp3"
        )
        == InputSourceType.LOCAL_FILE
    )

    assert (
        detect_input_source_type(
            "https://example.com/sample.mp3"
        )
        == InputSourceType.PUBLIC_URL
    )


def test_path_containment(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "jobs"
    child = (
        parent
        / "job"
        / "input.wav"
    )
    outside = tmp_path / "outside.wav"

    assert is_path_within_directory(
        child,
        parent,
    )
    assert not is_path_within_directory(
        outside,
        parent,
    )


def test_ensure_directory(
    tmp_path: Path,
) -> None:
    directory = ensure_directory(
        tmp_path / "nested"
    )

    assert directory.is_dir()