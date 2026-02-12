"""Structured logging for the agentbreeding platform.

Provides a pre-configured logger with structured JSON output for production
and human-readable output for development.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from typing import Any

from rich.logging import RichHandler


def get_logger(name: str = "agentbreeding", level: str | None = None) -> logging.Logger:
    """Get a configured logger instance.

    Args:
        name: Logger name (typically module name).
        level: Override log level. Defaults to LOG_LEVEL env var or INFO.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # Already configured

    if level is None:
        try:
            from agentbreeding.core.config import get_settings
            level = get_settings().log_level
        except Exception:
            level = "INFO"

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Rich handler for pretty terminal output
    handler = RichHandler(
        show_time=True,
        show_path=False,
        markup=True,
        rich_tracebacks=True,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

    return logger
