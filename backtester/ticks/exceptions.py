"""Errors raised by tick loaders (standalone from ``backtester.data`` package)."""

from __future__ import annotations

__all__ = [
    "TickDataError",
    "TickDataValidationError",
    "TickEmptyDatasetError",
    "TickMissingColumnsError",
]


class TickDataError(Exception):
    """Base class for tick-data errors."""


class TickDataValidationError(TickDataError):
    """Raised when tick input fails validation."""


class TickMissingColumnsError(TickDataValidationError):
    """Required columns are absent."""

    def __init__(self, missing: tuple[str, ...], available: tuple[str, ...]) -> None:
        self.missing = missing
        self.available = available
        super().__init__(
            f"missing required columns: {sorted(missing)!r}; "
            f"available columns: {sorted(available)!r}"
        )


class TickEmptyDatasetError(TickDataValidationError):
    """No usable rows after load or filter."""
