"""Structured application logging utilities."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from src.config.constants import VALID_LOG_LEVELS
from src.utils.files import ensure_directory


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(
        self,
        record: logging.LogRecord,
    ) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(
                UTC
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field_name in (
            "job_id",
            "agent_name",
            "event_name",
        ):
            value = getattr(
                record,
                field_name,
                None,
            )

            if value is not None:
                log_entry[field_name] = str(
                    value
                )

        if record.exc_info:
            log_entry["exception"] = (
                self.formatException(
                    record.exc_info
                )
            )

        return json.dumps(
            log_entry,
            ensure_ascii=False,
            default=str,
        )


def configure_logging(
    log_level: str,
    logs_directory: str | Path,
) -> Path:
    """Configure console and application-file logging."""

    normalized_level = (
        log_level
        .strip()
        .upper()
    )

    if (
        normalized_level
        not in VALID_LOG_LEVELS
    ):
        raise ValueError(
            f"Invalid log level: {normalized_level}"
        )

    logs_path = ensure_directory(
        logs_directory
    )

    log_file = (
        logs_path
        / "application.log"
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(
        normalized_level
    )

    root_logger.handlers.clear()

    formatter = JsonFormatter()

    console_handler = (
        logging.StreamHandler()
    )
    console_handler.setLevel(
        normalized_level
    )
    console_handler.setFormatter(
        formatter
    )

    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8",
    )
    file_handler.setLevel(
        normalized_level
    )
    file_handler.setFormatter(
        formatter
    )

    root_logger.addHandler(
        console_handler
    )
    root_logger.addHandler(
        file_handler
    )

    return log_file


def get_logger(
    name: str,
) -> logging.Logger:
    """Return a named logger."""

    return logging.getLogger(name)


def log_agent_event(
    logger: logging.Logger,
    *,
    message: str,
    job_id: UUID | str,
    agent_name: str,
    event_name: str,
    level: int = logging.INFO,
) -> None:
    """Write a structured agent lifecycle event."""

    logger.log(
        level,
        message,
        extra={
            "job_id": str(job_id),
            "agent_name": agent_name,
            "event_name": event_name,
        },
    )