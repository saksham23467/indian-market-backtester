"""Centralised logging configuration for the backtester.

Modules should obtain their logger via ``logging.getLogger(__name__)`` and rely
on the application entrypoint to call :func:`setup_logging` exactly once.
"""

from __future__ import annotations

import logging
import logging.config
import sys
from typing import Any

__all__ = ["DEFAULT_FORMAT", "setup_logging"]

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int | str = logging.INFO,
    *,
    json: bool = False,
    stream: Any = sys.stderr,
) -> None:
    """Configure the root logger.

    Parameters
    ----------
    level :
        Logging level (numeric or name, e.g. ``"INFO"``).
    json :
        If ``True``, emit one JSON object per log record. Useful when piping
        backtest output into log aggregators.
    stream :
        Output stream (defaults to :data:`sys.stderr`).
    """
    raise NotImplementedError("setup_logging is not implemented yet.")
