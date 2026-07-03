"""NSE / BSE market calendar helpers.

The cash equity session for both NSE and BSE runs from **09:15 to 15:30 IST**.
The pre-open session (09:00–09:15) and post-close session (15:40–16:00) are
not modelled here.

The :data:`NSE_HOLIDAYS` set is a placeholder — populate it from the official
NSE holiday circular for each calendar year.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, time
from typing import Final
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

__all__ = [
    "MARKET_CLOSE",
    "MARKET_OPEN",
    "NSE_HOLIDAYS",
    "PRE_OPEN_END",
    "PRE_OPEN_START",
    "TIMEZONE",
    "is_session_open",
    "is_trading_day",
    "next_trading_day",
    "previous_trading_day",
]

TIMEZONE: Final[ZoneInfo] = ZoneInfo("Asia/Kolkata")

MARKET_OPEN: Final[time] = time(9, 15)
MARKET_CLOSE: Final[time] = time(15, 30)

PRE_OPEN_START: Final[time] = time(9, 0)
PRE_OPEN_END: Final[time] = time(9, 15)

NSE_HOLIDAYS: Final[frozenset[date]] = frozenset(
    {
        date(2024, 1, 26),
        date(2024, 3, 8),
        date(2024, 3, 25),
        date(2024, 3, 29),
        date(2024, 4, 11),
        date(2024, 4, 17),
        date(2024, 5, 1),
        date(2024, 6, 17),
        date(2024, 7, 17),
        date(2024, 8, 15),
        date(2024, 10, 2),
        date(2024, 11, 1),
        date(2024, 11, 15),
        date(2024, 12, 25),
    }
)


def is_trading_day(d: date) -> bool:
    """Return ``True`` if ``d`` is a trading day on NSE/BSE.

    A trading day is any weekday (Mon–Fri) that is not in :data:`NSE_HOLIDAYS`.
    """
    raise NotImplementedError("is_trading_day is not implemented yet.")


def is_session_open(ts: datetime) -> bool:
    """Return ``True`` if ``ts`` is during the regular cash session.

    ``ts`` must be timezone-aware; it will be converted to IST internally.
    """
    raise NotImplementedError("is_session_open is not implemented yet.")


def next_trading_day(d: date) -> date:
    """Return the next trading day strictly after ``d``."""
    raise NotImplementedError("next_trading_day is not implemented yet.")


def previous_trading_day(d: date) -> date:
    """Return the previous trading day strictly before ``d``."""
    raise NotImplementedError("previous_trading_day is not implemented yet.")
