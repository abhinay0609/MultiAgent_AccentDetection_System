"""File, path, and public-URL validation utilities."""

import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urlparse

from src.config.constants import (
    LOOM_HOSTS,
    PRIVATE_HOSTNAMES,
    SUPPORTED_DIRECT_MEDIA_EXTENSIONS,
    SUPPORTED_INPUT_FORMATS,
    SUPPORTED_URL_SCHEMES,
    YOUTUBE_HOSTS,
    InputSourceType,
    SupportedURLType,
)

SAFE_FILENAME_PATTERN = re.compile(
    r"[^A-Za-z0-9._-]+"
)


def sanitize_filename(
    filename: str,
) -> str:
    """Remove path components and unsafe characters."""

    original_name = Path(filename).name.strip()

    if not original_name:
        raise ValueError(
            "Filename cannot be empty."
        )

    safe_name = SAFE_FILENAME_PATTERN.sub(
        "_",
        original_name,
    ).lstrip(".")

    if not safe_name:
        raise ValueError(
            "Filename does not contain usable characters."
        )

    return safe_name


def get_file_extension(
    file_path: str | Path,
) -> str:
    """Return a lowercase extension including the leading dot."""

    return Path(file_path).suffix.strip().lower()


def is_supported_input(
    file_path: str | Path,
) -> bool:
    """Return whether a local file extension is supported."""

    return (
        get_file_extension(file_path)
        in SUPPORTED_INPUT_FORMATS
    )


def validate_supported_input(
    file_path: str | Path,
) -> None:
    """Raise an error if the local file extension is unsupported."""

    extension = get_file_extension(file_path)

    if extension not in SUPPORTED_INPUT_FORMATS:
        supported = ", ".join(
            sorted(SUPPORTED_INPUT_FORMATS)
        )

        raise ValueError(
            f"Unsupported input format '{extension}'. "
            f"Supported formats: {supported}."
        )


def validate_file_exists(
    file_path: str | Path,
) -> Path:
    """Resolve and validate a local file."""

    resolved_path = (
        Path(file_path)
        .expanduser()
        .resolve()
    )

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"File does not exist: {resolved_path}"
        )

    if not resolved_path.is_file():
        raise ValueError(
            f"Path is not a file: {resolved_path}"
        )

    return resolved_path


def get_file_size_bytes(
    file_path: str | Path,
) -> int:
    """Return the byte size of a validated local file."""

    return validate_file_exists(
        file_path
    ).stat().st_size


def validate_file_size(
    file_path: str | Path,
    maximum_size_bytes: int,
) -> int:
    """Validate that a local file is non-empty and within its limit."""

    if maximum_size_bytes <= 0:
        raise ValueError(
            "maximum_size_bytes must be greater than zero."
        )

    file_size = get_file_size_bytes(
        file_path
    )

    if file_size == 0:
        raise ValueError(
            "Input file is empty."
        )

    if file_size > maximum_size_bytes:
        raise ValueError(
            f"File size {file_size} bytes exceeds the "
            f"maximum of {maximum_size_bytes} bytes."
        )

    return file_size


def ensure_directory(
    directory_path: str | Path,
) -> Path:
    """Create a directory and return its absolute path."""

    path = (
        Path(directory_path)
        .expanduser()
        .resolve()
    )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not path.is_dir():
        raise RuntimeError(
            f"Unable to create directory: {path}"
        )

    return path


def is_path_within_directory(
    path: str | Path,
    parent_directory: str | Path,
) -> bool:
    """Return whether a resolved path is inside a parent directory."""

    resolved_path = (
        Path(path)
        .expanduser()
        .resolve()
    )
    resolved_parent = (
        Path(parent_directory)
        .expanduser()
        .resolve()
    )

    try:
        resolved_path.relative_to(
            resolved_parent
        )
        return True
    except ValueError:
        return False


def normalize_hostname(
    hostname: str,
) -> str:
    """Normalize a hostname for comparison."""

    return hostname.strip().lower().rstrip(".")


def is_private_ip_address(
    ip_value: str,
) -> bool:
    """Return whether an IP address is unsuitable for public download."""

    ip_address = ipaddress.ip_address(
        ip_value
    )

    return any(
        (
            ip_address.is_private,
            ip_address.is_loopback,
            ip_address.is_link_local,
            ip_address.is_multicast,
            ip_address.is_reserved,
            ip_address.is_unspecified,
        )
    )


def validate_public_hostname(
    hostname: str,
    *,
    resolve_dns: bool = False,
) -> str:
    """Reject localhost, private IPs and unsafe resolved addresses."""

    normalized_host = normalize_hostname(
        hostname
    )

    if not normalized_host:
        raise ValueError(
            "Public URL must contain a hostname."
        )

    if (
        normalized_host in PRIVATE_HOSTNAMES
        or normalized_host.endswith(".local")
    ):
        raise ValueError(
            "Local or private hostnames are not allowed."
        )

    try:
        if is_private_ip_address(
            normalized_host
        ):
            raise ValueError(
                "Private or local IP addresses are not allowed."
            )
    except ValueError as error:
        if "not allowed" in str(error):
            raise
        # The supplied host is a name rather than a literal IP address.

    if resolve_dns:
        try:
            address_records = socket.getaddrinfo(
                normalized_host,
                None,
            )
        except socket.gaierror as error:
            raise ValueError(
                "The URL hostname could not be resolved."
            ) from error

        resolved_addresses = {
            record[4][0]
            for record in address_records
        }

        for resolved_address in resolved_addresses:
            if is_private_ip_address(
                resolved_address
            ):
                raise ValueError(
                    "URL hostname resolves to a private "
                    "or local IP address."
                )

    return normalized_host


def validate_public_url(
    url: str,
    *,
    resolve_dns: bool = False,
) -> str:
    """Validate URL syntax and its public-network boundary."""

    cleaned_url = url.strip()

    if not cleaned_url:
        raise ValueError(
            "Public URL cannot be empty."
        )

    parsed_url = urlparse(
        cleaned_url
    )

    if (
        parsed_url.scheme.lower()
        not in SUPPORTED_URL_SCHEMES
    ):
        raise ValueError(
            "Only HTTP and HTTPS URLs are supported."
        )

    if parsed_url.username or parsed_url.password:
        raise ValueError(
            "URLs containing embedded credentials are not allowed."
        )

    if not parsed_url.hostname:
        raise ValueError(
            "Public URL must contain a hostname."
        )

    validate_public_hostname(
        parsed_url.hostname,
        resolve_dns=resolve_dns,
    )

    return cleaned_url


def classify_public_url(
    url: str,
) -> SupportedURLType:
    """Classify a validated public URL."""

    validated_url = validate_public_url(
        url,
        resolve_dns=False,
    )

    parsed_url = urlparse(
        validated_url
    )

    hostname = normalize_hostname(
        parsed_url.hostname or ""
    )

    if hostname in YOUTUBE_HOSTS:
        return SupportedURLType.YOUTUBE

    if hostname in LOOM_HOSTS:
        return SupportedURLType.LOOM

    path_extension = Path(
        parsed_url.path
    ).suffix.lower()

    if (
        path_extension
        in SUPPORTED_DIRECT_MEDIA_EXTENSIONS
    ):
        return SupportedURLType.DIRECT_MEDIA

    return SupportedURLType.GENERIC_PUBLIC_URL


def detect_input_source_type(
    source: str | Path,
) -> InputSourceType:
    """Determine whether input is a local file or public URL."""

    source_text = str(source).strip()
    parsed_url = urlparse(
        source_text
    )

    if (
        parsed_url.scheme.lower()
        in SUPPORTED_URL_SCHEMES
    ):
        validate_public_url(
            source_text,
            resolve_dns=False,
        )

        return InputSourceType.PUBLIC_URL

    return InputSourceType.LOCAL_FILE