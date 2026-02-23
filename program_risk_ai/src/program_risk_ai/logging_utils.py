"""
logging_utils.py - Structured logging configuration for Program Risk AI.

Why this module exists:
    Python's default logging is functional but produces inconsistent output
    across modules. This module provides a single setup function that every
    entry point (CLI, API, web) calls once at startup to configure a uniform,
    structured log format. Using Rich for console output makes logs readable
    during development without requiring a log aggregation service.

Design decisions:
    - We use Python's standard logging (not loguru or structlog) to minimize
      dependencies and maximize compatibility with third-party libraries that
      emit standard log records.
    - Rich's RichHandler is used for pretty console output in dev mode.
    - A plain FileHandler with JSON-like formatting is added for machine-
      readable log files in the runs/ directory.
    - Log level is controlled by the LOG_LEVEL environment variable so it
      can be changed without code edits.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JsonFormatter(logging.Formatter):
    """
    Formats log records as single-line JSON objects.

    This makes logs easy to parse with tools like jq or ingest into
    log aggregation systems (Splunk, ELK, etc.) if the platform grows.
    Each record includes timestamp, level, logger name, message, and
    any extra fields attached to the record.
    """

    def format(self, record: logging.LogRecord) -> str:
        # Build the base log document.
        log_doc: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Include exception info if present.
        if record.exc_info:
            log_doc["exc"] = self.formatException(record.exc_info)

        # Include any extra fields attached via logger.info("msg", extra={...}).
        for key, value in record.__dict__.items():
            if key not in (
                "args", "asctime", "created", "exc_info", "exc_text",
                "filename", "funcName", "id", "levelname", "levelno",
                "lineno", "module", "msecs", "message", "msg", "name",
                "pathname", "process", "processName", "relativeCreated",
                "stack_info", "thread", "threadName",
            ):
                log_doc[key] = value

        return json.dumps(log_doc, default=str)


def setup_logging(
    level: str | None = None,
    log_file: Path | None = None,
    use_rich: bool = True,
) -> logging.Logger:
    """
    Configure root logger with console and optional file handlers.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR). Defaults to
               the LOG_LEVEL environment variable, then INFO.
        log_file: Optional path to write JSON-formatted log file. If None,
                  file logging is skipped.
        use_rich: Whether to use Rich's pretty console handler. Set False
                  in non-interactive environments (e.g., CI pipelines).

    Returns:
        The configured root logger.
    """
    # Resolve log level from argument, env var, or default.
    resolved_level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)

    # Get the root logger and clear any existing handlers to avoid duplicate
    # output when setup_logging is called multiple times (e.g., in tests).
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(numeric_level)

    if use_rich:
        # Rich handler provides colored, formatted output with tracebacks.
        # Import here to keep the module importable even if rich is not
        # installed (though it is listed as a dependency).
        try:
            from rich.logging import RichHandler

            rich_handler = RichHandler(
                level=numeric_level,
                show_time=True,
                show_path=True,
                rich_tracebacks=True,
                markup=False,  # Avoid accidental markup interpretation in messages
            )
            root_logger.addHandler(rich_handler)
        except ImportError:
            # Fallback to plain stream handler if rich is somehow unavailable.
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setLevel(numeric_level)
            stream_handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
            )
            root_logger.addHandler(stream_handler)
    else:
        # Plain stream handler for non-interactive use.
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root_logger.addHandler(stream_handler)

    # Optional JSON file handler for persistent, machine-readable logs.
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(JsonFormatter())
        root_logger.addHandler(file_handler)

    # Suppress overly verbose third-party loggers that pollute output.
    for noisy_logger in ("matplotlib", "PIL", "urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger. Use this in every module instead of logging.getLogger
    directly so the naming convention stays consistent.

    Args:
        name: Typically __name__ from the calling module.

    Returns:
        A Logger instance with the given name.
    """
    return logging.getLogger(name)
