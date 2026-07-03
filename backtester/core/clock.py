"""Simulation clock that advances through the backtest in IST."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

__all__ = ["SimulationClock"]


class SimulationClock:
    """Drives the backtest forward through trading sessions.

    The clock is timezone-aware (``Asia/Kolkata``) and yields timestamps inside
    the configured intraday session window (defaults to NSE cash: 09:15–15:30).

    Parameters
    ----------
    start :
        Inclusive start date.
    end :
        Inclusive end date.
    session_open :
        Daily session open (default ``09:15``).
    session_close :
        Daily session close (default ``15:30``).
    bar_interval :
        Time delta between successive bars (default 1 minute).
    timezone :
        IANA timezone name (default ``"Asia/Kolkata"``).
    """

    def __init__(
        self,
        start: date,
        end: date,
        session_open: time = time(9, 15),
        session_close: time = time(15, 30),
        bar_interval: timedelta = timedelta(minutes=1),
        timezone: str = "Asia/Kolkata",
    ) -> None:
        self.start = start
        self.end = end
        self.session_open = session_open
        self.session_close = session_close
        self.bar_interval = bar_interval
        self.tzinfo = ZoneInfo(timezone)
        self._current: datetime | None = None

    @property
    def current(self) -> datetime | None:
        """Current simulation timestamp, or ``None`` before the first tick."""
        return self._current

    def is_within_session(self, ts: datetime) -> bool:
        """Return ``True`` if ``ts`` falls inside the configured session window."""
        raise NotImplementedError("SimulationClock.is_within_session is not implemented yet.")

    def advance(self) -> datetime:
        """Advance to the next simulation timestamp and return it."""
        raise NotImplementedError("SimulationClock.advance is not implemented yet.")

    def __iter__(self) -> Iterator[datetime]:
        """Iterate through all simulation timestamps from ``start`` to ``end``."""
        raise NotImplementedError("SimulationClock.__iter__ is not implemented yet.")

    def __repr__(self) -> str:
        return (
            f"SimulationClock(start={self.start!r}, end={self.end!r}, "
            f"session={self.session_open}-{self.session_close}, tz={self.tzinfo.key})"
        )
