"""Column names for tick CSV / Parquet feeds."""

from __future__ import annotations

from typing import Final, Literal

TICK_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "symbol",
    "last_price",
    "volume",
)

TICK_OPTIONAL_COLUMNS: Final[tuple[str, ...]] = (
    "bid",
    "ask",
    "bid_qty",
    "ask_qty",
    "oi",
)

CandleInterval = Literal["1min", "3min", "5min", "15min"]

__all__ = [
    "TICK_OPTIONAL_COLUMNS",
    "TICK_REQUIRED_COLUMNS",
    "CandleInterval",
]
